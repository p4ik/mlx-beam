"""The renderer decision for a checkpoint, and the engine on a renderer
without template text: mistral-common (transformers' MistralCommonBackend)
hands ids back, names no template and takes the tool-call parser from the
vocabulary. A stand-in with that shape runs the real tokenizer wrapper and
the real prompt path. The real backend runs here too, over the tekken
vocabulary mistral-common ships, for what only it can show: the
detokenizer the loader picks for it, the bytes of its tokens, and the
tool-call ids its validator takes."""

import hashlib
import importlib.resources
import json
import re
import shutil
import socket
import string
from pathlib import Path
from types import SimpleNamespace

import pytest
from transformers.tokenization_mistral_common import (
    MistralCommonBackend as RealMistralCommonBackend,
)

from mlx_beam import cli, renderer, server
from mlx_beam._vendor.mlx_lm import tokenizer_utils, utils
from mlx_beam._vendor.mlx_lm.tokenizer_utils import TokenizerWrapper
from mlx_beam._vendor.mlx_lm.tool_parsers import mistral
from mlx_beam.api import chat, messages, responses, roles, tool_support
from mlx_beam.api.defaults import RequestDefaults
from mlx_beam.api.errors import ApiError
from mlx_beam.api.reasoning import effort_capability
from mlx_beam.api.text import TextAssembler, logprob_entry
from mlx_beam.chat_formats import mistral_common
from mlx_beam.engine import Engine
from mlx_beam.engine.request import TokenEvent
from mlx_beam.server import Served
from tests.stub_tokenizer import names
from tests.test_api import word_tokenizer
from tests.test_families import FakeHF
from tests.test_quantized_kv import TINY_LLAMA, tiny_llama
from tests.test_tool_parsers import BETWEEN_THE_TAGS, ON_LINES, checkpoint

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "calc",
            "description": "Evaluate",
            "parameters": {
                "type": "object",
                "properties": {"expr": {"type": "string"}},
                "required": ["expr"],
            },
        },
    }
]


class MistralCommonBackend:
    """What the engine reads of transformers' MistralCommonBackend: no
    template text, a vocabulary with the control tokens, and
    `apply_chat_template` that renders ids (a dict with the pixel values
    when the messages carry images), taking any keyword without complaint.
    The class name is what the vision package detects."""

    chat_template = None
    eos_token_id = 2
    unk_token_id = 0
    SPECIAL = {"<unk>": 0, "<s>": 1, "</s>": 2, "[INST]": 3, "[/INST]": 4}
    ROLES = {"system": 17, "user": 3, "assistant": 5, "tool": 7}

    def __init__(self, tools_trained=True):
        self.vocab = dict(self.SPECIAL)
        if tools_trained:
            self.vocab["[TOOL_CALLS]"] = 9
        self.init_kwargs = {}
        self.calls = []

    def get_vocab(self):
        return dict(self.vocab)

    def convert_tokens_to_ids(self, token):
        return self.vocab.get(token, self.unk_token_id)

    def encode(self, text, add_special_tokens=False):
        # Control tokens written as text are plain words to mistral-common.
        return [100 + (ord(c) % 50) for c in text]

    def decode(self, ids, **kw):
        # One id stands for all tools, so their names come from the last render.
        tools = self.calls[-1]["tools"] if self.calls else None
        return names(tools) + " ".join(str(i) for i in ids)

    def apply_chat_template(
        self,
        conversation,
        tools=None,
        add_generation_prompt=False,
        continue_final_message=False,
        tokenize=True,
        return_dict=True,
        **kwargs,
    ):
        self.calls.append({"tools": tools, "kwargs": kwargs})
        ids = [1]
        if tools:
            ids.append(11)
        for m in conversation:
            if m["role"] not in self.ROLES:
                raise ValueError(f"unknown role {m['role']}")
            ids.append(self.ROLES[m["role"]])
            content = m.get("content")
            if isinstance(content, str):
                ids += self.encode(content)
            elif isinstance(content, list):
                for part in content:
                    if part.get("type") == "text":
                        ids += self.encode(part["text"])
                    elif part.get("type") == "image_url":
                        ids += [10, 10, 12, 10, 10, 13]
            for call in m.get("tool_calls") or ():
                ids += [9] + self.encode(call["function"]["name"])
        if not tokenize:
            return self.decode(ids)
        if not return_dict:
            return ids
        return {"input_ids": ids, "attention_mask": [1] * len(ids)}


def wrapped(tools_trained=True):
    return TokenizerWrapper(MistralCommonBackend(tools_trained))


def test_choose_takes_mistral_common_for_a_tekken_checkpoint(tmp_path):
    """Without tekken.json the template path; with it mistral-common -
    also when a conversion added a template beside it (the note says what the
    template is for then). A template on the command line keeps the
    tokenizer on the template path whatever the checkpoint ships."""
    assert renderer.choose(tmp_path).name == "jinja"
    (tmp_path / "tekken.json").write_text("{}")
    chosen = renderer.choose(tmp_path)
    assert chosen.name == "mistral-common"
    assert chosen.tokenizer_kwargs.keys() == {"backend_loader"} and chosen.note is None
    (tmp_path / "tokenizer_config.json").write_text(json.dumps({"chat_template": "x"}))
    assert "only its default system prompt" in renderer.choose(tmp_path).note
    assert renderer.choose(tmp_path, "{{ flag }}").tokenizer_kwargs == {
        "mistral_format": False
    }


def test_the_tool_parser_comes_from_the_vocabulary():
    """No template names the parser, so the `[TOOL_CALLS]` token does:
    its id straight from the vocabulary (encoded as text it would be
    words), mlx-lm's mistral parser behind it; a vocabulary without the
    token gets none."""
    tok = wrapped()
    assert not tok.has_tool_calling
    assert mistral_common.install_tool_parser(tok) == "mistral"
    assert tok.has_tool_calling and tok.tool_parser_type == "mistral"
    assert tok.tool_call_start == "[TOOL_CALLS]" and tok.tool_call_start_tokens == (9,)
    assert tok.tool_parser('calc[ARGS]{"expr": "2+2"}', TOOLS) == {
        "name": "calc",
        "arguments": {"expr": "2+2"},
    }
    assert mistral_common.install_tool_parser(tok) == "mistral"  # idempotent
    assert mistral_common.install_tool_parser(wrapped(tools_trained=False)) is None


def test_the_prompt_path_runs_on_ids_alone():
    """Through the real wrapper and the real chat path: the wrapper's
    template probes find no text and settle (no thinking, no effort
    kwarg, developer rendered as system), the prompt comes back as ids
    with the tools passed through, and a tool-call turn renders."""
    tok = wrapped()
    mistral_common.install_tool_parser(tok)
    assert tok.has_chat_template and not tok.has_thinking
    assert roles.developer_rendering(tok) == "as system"
    defaults = RequestDefaults(compatibility_mode="reasoning")
    body = {
        "model": "m",
        "messages": [
            {"role": "developer", "content": "brief"},
            {"role": "user", "content": "2+2?"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "abcdefghi",
                        "type": "function",
                        "function": {"name": "calc", "arguments": '{"expr": "2+2"}'},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "abcdefghi", "content": "4"},
        ],
        "tools": TOOLS,
        "reasoning_effort": "low",
    }
    req = chat.parse_chat_request(body, "m", defaults)
    ids = chat.build_prompt(tok, req)
    backend = tok._tokenizer
    assert isinstance(ids, list) and ids[:2] == [1, 11] and 17 in ids and 9 in ids
    assert backend.calls[-1]["tools"] == TOOLS


def test_a_think_pair_in_the_vocabulary_is_no_capability_on_ids_alone():
    """`[THINK]` and `[/THINK]` in the vocabulary are known as markers, but
    this renderer has no template text that could switch the block or open
    it: no thinking is reported, a block the model writes stays answer
    text, and thinking off is nothing to refuse."""

    class WithThinkPair(MistralCommonBackend):
        SPECIAL = {**MistralCommonBackend.SPECIAL, "[THINK]": 14, "[/THINK]": 15}

    tok = TokenizerWrapper(WithThinkPair())
    assert (tok.think_start, tok.think_markers.name) == ("[THINK]", "think")
    assert tok.think_start_tokens == (14,) and tok.think_end_tokens == (15,)
    assert not tok.has_thinking and tok.thinking_switch is None
    body = {"messages": [{"role": "user", "content": "hi"}], "enable_thinking": False}
    prompt = chat.build_prompt(tok, chat.parse_chat_request(body, "m"))
    assert chat.reasoning_limits(tok, prompt, 100) is None
    asm = TextAssembler(tok, prompt_tokens=prompt, tools=None)
    deltas = [asm.feed(TokenEvent(t, -0.1)) for t in (14, 101, 15, 102)]
    deltas.append(asm.feed(TokenEvent(tok.eos_token_id, -0.1, "stop")))
    assert not any(d.reasoning for d in deltas)
    assert "".join(d.content for d in deltas).split() == ["14", "101", "15", "102"]


# What mistral-common's validators take as a tool-call id (v3 to v11).
VALID_ID = re.compile(r"^[a-zA-Z0-9]{9}$")
BASE62 = string.digits + string.ascii_uppercase + string.ascii_lowercase
TEXT = "Grün heißt Küstenökosystem, Čeština, ę, ā 🌊"
CALL = 'calc[ARGS]{"expr": "2+2"}'


@pytest.fixture(scope="module")
def tekken_folder(tmp_path_factory):
    """The v3 tekken vocabulary mistral-common ships beside a tokenizer.json
    with a ByteLevel decoder, as the published conversions carry it (what
    the loader read the detokenizer off)."""
    root = tmp_path_factory.mktemp("tekken")
    data = importlib.resources.files("mistral_common") / "data" / "tekken_240911.json"
    with importlib.resources.as_file(data) as src:
        shutil.copy(src, root / "tekken.json")
    (root / "tokenizer.json").write_text(json.dumps({"decoder": {"type": "ByteLevel"}}))
    (root / "config.json").write_text(json.dumps(TINY_LLAMA))
    return root


@pytest.fixture(scope="module")
def tekken(tekken_folder):
    """The real backend over that vocabulary, loaded the way the engine loads
    a checkpoint."""
    tok = tokenizer_utils.load(tekken_folder, {"mistral_format": True})
    mistral_common.install_tool_parser(tok)
    return tok


def write_tekken(folder, version, settings=None):
    """A checkpoint with the format of a version, over the vocabulary that
    mistral-common ships; `settings`: which of the model it writes into the prompt."""
    from mistral_common.tokens.tokenizers.base import SpecialTokens
    from mistral_common.tokens.tokenizers.tekken import Tekkenizer

    data = importlib.resources.files("mistral_common") / "data" / "tekken_240911.json"
    file = json.loads(data.read_text())
    file["config"]["version"] = version
    old = [token["token_str"] for token in Tekkenizer.DEPRECATED_SPECIAL_TOKENS]
    names = dict.fromkeys([*old, *(token.value for token in SpecialTokens)])
    file["special_tokens"] = [
        {"rank": rank, "token_str": name, "is_control": True}
        for rank, name in enumerate(names)
    ]
    if settings is not None:
        file["model_settings_builder"] = settings
    (folder / "tekken.json").write_text(json.dumps(file))
    (folder / "config.json").write_text(json.dumps(TINY_LLAMA))


def tekken_of(folder, version, settings=None):
    """The real backend of a version (`write_tekken`)."""
    write_tekken(folder, version, settings)
    tok = tokenizer_utils.load(folder, {"mistral_format": True})
    if effort_capability(tok).source == "renderer":
        mistral_common.use_think_marks(tok)
    return tok


def with_effort(default, *values) -> dict:
    effort = {"values": values, "accepts_none": True, "default": default}
    return {"reasoning_effort": effort}


@pytest.mark.parametrize(
    "version, settings, levels, takes_off",
    [
        ("v7", None, None, None),
        ("v13", None, None, None),
        # The library passes over a word that these settings do not have.
        ("v15", {}, None, None),
        ("v15", with_effort("high", "none", "high"), ["high"], True),
        ("v15", with_effort("none", "none", "high"), ["high"], True),
        ("v15", with_effort("high", "low", "high"), ["low", "high"], False),
    ],
)
def test_the_levels_of_mistral_common_are_those_of_its_settings(
    tmp_path, version, settings, levels, takes_off
):
    tok = tekken_of(tmp_path, version, settings)
    told = effort_capability(tok).describe()
    if levels is None:
        assert told == {"source": "none"} and not tok.has_thinking
    else:
        default = settings["reasoning_effort"]["default"]
        assert (told["levels"], told["takes_off"], told["default"]) == (
            levels,
            takes_off,
            default,
        )
        assert tok.has_thinking
    # Off is no wish that an unread level beside it could spoil.
    own = {"enable_thinking": False, "reasoning_effort": "high"}
    asked = {"messages": [{"role": "user", "content": "hi"}]}
    if takes_off is not False:
        req = chat.parse_chat_request({**asked, "chat_template_kwargs": own}, "m")
        assert chat.build_prompt(tok, req)


@pytest.mark.parametrize("default", ["none", "high"])
def test_a_model_of_mistral_common_thinks_as_long_as_it_may(tmp_path, default):
    tok = tekken_of(tmp_path, "v15", with_effort(default, "none", "high"))
    backend = tok._tokenizer

    def asked(**fields):
        body = {"messages": [{"role": "user", "content": "hi"}], **fields}
        generation = chat.to_generation_request(tok, chat.parse_chat_request(body, "m"))
        return backend.decode(generation.tokens), generation.reasoning

    for fields in ({"enable_thinking": False}, {"max_reasoning_tokens": 0}):
        assert '"reasoning_effort": "none"' in asked(**fields)[0]
    assert f'"reasoning_effort": "{default}"' in asked()[0]
    for fields in ({}, {"enable_thinking": True}, {"reasoning_effort": "high"}):
        prompt, limits = asked(**fields, max_reasoning_tokens=50)
        assert '"reasoning_effort": "high"' in prompt and limits.max_tokens == 50
    # What it writes between the marks is its reasoning.
    start, end = (tok.convert_tokens_to_ids(m) for m in ("[THINK]", "[/THINK]"))
    why, answer = (tok.encode(t, add_special_tokens=False) for t in ("why", "so"))
    asm = TextAssembler(tok, prompt_tokens=[1], tools=None)
    deltas = [asm.feed(TokenEvent(t, -0.1)) for t in (start, *why, end, *answer)]
    deltas.append(asm.feed(TokenEvent(tok.eos_token_id, -0.1, "stop")))
    assert "".join(d.reasoning or "" for d in deltas) == "why"
    assert "".join(d.content for d in deltas) == "so"
    assert limits.close == (end,)


def test_the_tools_are_seen_in_a_prompt_that_is_ids(tekken, monkeypatch):
    from transformers import tokenization_mistral_common as backend

    warned = []
    monkeypatch.setattr(backend.logger, "warning", lambda text, *_: warned.append(text))
    text = {"type": "text", "text": "2+2?"}
    turns = [{"role": "user", "content": "2+2?"}]
    with_image = [{"role": "user", "content": [text, {"type": "image"}]}]
    assert tool_support.takes_tools(tekken)
    assert tool_support._shows(tekken, turns, TOOLS * 2, {}) is True
    # The text path takes no image, so a word stands for it.
    assert tool_support._shows(tekken, with_image, TOOLS, {}) is None
    words = tool_support._without_images(with_image)
    assert tool_support._shows(tekken, words, TOOLS, {}) is True
    # For a text the library warns on every call, and no operator can change it.
    body = {"messages": turns, "tools": TOOLS}
    assert chat.build_prompt(tekken, chat.parse_chat_request(body, "m"))
    assert warned == []


def _started(folder, monkeypatch, *flags, tokenizer=None, code=0):
    """What `beam serve` hands to the server for the checkpoint in `folder`,
    with a tiny model in place of its own and `tokenizer`, when given; None
    where the start stops with `code`, before it reads the weights."""
    served, weights = [], []

    def load_tokenizer(path, tokenizer_config, **kwargs):
        return tokenizer or tokenizer_utils.load(Path(path), tokenizer_config)

    monkeypatch.setattr(utils, "load_tokenizer", load_tokenizer)

    def load_model(path, **kwargs):
        weights.append(path)
        return tiny_llama(), {}

    monkeypatch.setattr(utils, "load_model", load_model)
    monkeypatch.setattr(server, "serve", lambda s, host, port: served.append(s))
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = str(probe.getsockname()[1])
    arguments = ["serve", "--model", str(folder), "--port", port, *flags]
    assert cli.main(arguments) == code and bool(weights) is (code == 0)
    return served[0] if served else None


@pytest.mark.parametrize(
    "text, want",
    [
        ('calc[ARGS]{"expr": "1", "timeout": 5}', "calc"),
        ('nope[ARGS]{"expr": "1"}', "nope"),
        # Its validator takes no such name in the next request.
        ('functions.nope[ARGS]{"expr": "1"}', None),
        (f'{"n" * 65}[ARGS]{{"expr": "1"}}', None),
        ('nope[ARGS]{"expr": "1', None),
        ("calc", None),
    ],
)
@pytest.mark.parametrize("version", ["v7", "v11", "v13"])
def test_a_call_of_mistral_that_does_not_fit_goes_out_and_comes_back(
    tmp_path, version, text, want
):
    """The format has no end marker: the stop token ends a call."""
    tok = tekken_of(tmp_path, version)
    mistral_common.install_tool_parser(tok)
    tools = json.loads(json.dumps(TOOLS))
    tools[0]["function"]["parameters"]["additionalProperties"] = False
    marker = tok.convert_tokens_to_ids("[TOOL_CALLS]")
    args = tok.convert_tokens_to_ids("[ARGS]")
    name, sep, values = text.partition("[ARGS]")
    enc = lambda s: tok.encode(s, add_special_tokens=False)  # noqa: E731
    ids = [marker, *enc(name), *([args] if sep else []), *enc(values)]
    for last, reason in ((tok.eos_token_id, "stop"), (ids[-1], "length")):
        asm = TextAssembler(tok, prompt_tokens=[1], tools=tools)
        sent = [*ids, last] if reason == "stop" else ids
        deltas = [asm.feed(TokenEvent(t, -0.1)) for t in sent[:-1]]
        deltas.append(asm.feed(TokenEvent(sent[-1], -0.1, reason)))
        calls = [c for d in deltas for c in d.tool_calls]
        is_call = want is not None and reason == "stop"
        assert [c["function"]["name"] for c in calls] == [want] * is_call
        if not is_call:
            assert name in "".join(d.content for d in deltas)
            continue
        turn = {"role": "assistant", "tool_calls": calls}
        result = {"role": "tool", "tool_call_id": calls[0]["id"], "content": "error"}
        asked = [{"role": "user", "content": "hi"}, turn, result]
        body = {"messages": asked, "tools": tools}
        ids_again = chat.build_prompt(tok, chat.parse_chat_request(body, "m"))
        assert want in tok.decode(ids_again)


def test_a_start_with_mistral_common_takes_the_parser_from_the_vocabulary(
    tekken_folder, monkeypatch, caplog
):
    with caplog.at_level("INFO"):
        started = _started(tekken_folder, monkeypatch)
    assert started.tokenizer.tool_parser_type == "mistral"
    assert started.chat_template_source == "mistral-common"
    said = "mistral-common renders the prompt; tool calls parsed by mistral"
    assert said in caplog.text


@pytest.mark.parametrize(
    "template, is_on_lines, said",
    [
        (ON_LINES, True, "parsed by qwen3_coder, values on lines of their own"),
        (BETWEEN_THE_TAGS, False, "parsed by qwen3_coder, values right between"),
        ("{{ messages }}", None, None),
    ],
)
def test_a_start_says_how_the_template_writes_the_values_of_a_tool_call(
    tmp_path, monkeypatch, caplog, template, is_on_lines, said
):
    tokenizer = checkpoint(tmp_path, template)
    (tmp_path / "config.json").write_text(json.dumps(TINY_LLAMA))
    with caplog.at_level("INFO"):
        started = _started(tmp_path, monkeypatch, tokenizer=tokenizer)
    assert started.health()["tools"].get("values_on_lines") is is_on_lines
    lines = [r.message for r in caplog.records if r.message.startswith("tool calls: ")]
    assert [said in line for line in lines] == ([True] if said else [])


def test_a_frontend_s_renderer_names_the_image_settings():
    """The library that renders the prompt prepares the images too: its
    settings key the prompt cache, not an image processor's."""

    def digest(size):
        encoder = SimpleNamespace(image_config=SimpleNamespace(size=size))
        library = SimpleNamespace(
            instruct_tokenizer=SimpleNamespace(image_encoder=encoder)
        )
        images = SimpleNamespace(to_dict=lambda: {"size": 1})
        front = SimpleNamespace(
            renderer=SimpleNamespace(tokenizer=library), image_processor=images
        )
        return cli._settings_digest(front)

    assert digest(1) == digest(1) != digest(2)
    bare = SimpleNamespace(renderer=SimpleNamespace(), image_processor=None)
    with pytest.raises(cli.StartupError, match="the renderer SimpleNamespace names no"):
        cli._settings_digest(bare)


@pytest.mark.parametrize("flags", [(), ("--chat-template", "{{ messages }}")])
def test_a_start_with_a_template_names_no_other_renderer(
    flags, tmp_path, monkeypatch, caplog
):
    (tmp_path / "config.json").write_text(json.dumps(TINY_LLAMA))
    tok = TokenizerWrapper(FakeHF((), "{{ messages }}"))
    with caplog.at_level("INFO"):
        started = _started(tmp_path, monkeypatch, *flags, tokenizer=tok)
    assert started.chat_template_source == ("flag" if flags else "model")
    assert "mistral-common" not in caplog.text and "Qwen4" not in caplog.text


@pytest.mark.parametrize(
    "args, said",
    [
        ({"enable_thinking": "maybe"}, "enable_thinking must be true or false"),
        ({"chat_template": "{{ messages }}"}, "chat_template is a setting"),
        ({"return_tensors": "np"}, "return_tensors is a setting"),
        ({"truncation": True, "max_length": 3}, "truncation is a setting"),
        ({"max_length": 3}, "max_length is a setting"),
        ({"bos_token": ""}, "bos_token is a setting"),
    ],
)
def test_template_arguments_no_request_could_send_stop_the_start(
    args, said, tekken_folder, caplog
):
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = str(probe.getsockname()[1])
    arguments = ["serve", "--model", str(tekken_folder), "--port", port]
    arguments += ["--chat-template-args", json.dumps(args)]
    with caplog.at_level("ERROR"):
        assert cli.main(arguments) == 3
    assert f"--chat-template-args: {said}" in caplog.text


@pytest.mark.parametrize(
    "args, name",
    [
        ({"add_default_bos_token": False}, "add_default_bos_token"),
        ({"thinking_mode": "chat"}, "thinking_mode"),
        ({"image_token": ""}, "image_token"),
        ({"reasoning_effort": "bogus"}, "unknown reasoning_effort 'bogus'"),
        ({"drop_thinking": False, "context": None, "reasoning_effort": "low"}, None),
    ],
)
def test_what_the_tokenizer_keeps_for_itself_stops_the_start(
    args, name, tmp_path, monkeypatch, caplog
):
    inner = word_tokenizer(("<image>",), None)._tokenizer
    inner._set_model_specific_special_tokens({"image_token": "<image>"})
    inner.save_pretrained(tmp_path)
    path = tmp_path / "tokenizer_config.json"
    config = {**json.loads(path.read_text()), "chat_template_type": "deepseek_v32"}
    path.write_text(json.dumps(config))
    (tmp_path / "config.json").write_text(json.dumps(TINY_LLAMA))
    flags = ("--chat-template-args", json.dumps(args))
    if name is None:
        # This format has no effort levels.
        assert _started(tmp_path, monkeypatch, *flags, code=3) is None
        nearest = ("--compatibility-mode", "reasoning")
        assert _started(tmp_path, monkeypatch, *flags, *nearest)
        return
    with caplog.at_level("ERROR"):
        assert _started(tmp_path, monkeypatch, *flags, code=3) is None
    said = name if name.startswith("unknown") else f"{name} is a setting of the"
    assert f"--chat-template-args: {said}" in caplog.text


REQUEST_FIELDS = {
    "tool_choice": "none",
    "temperature": 0.2,
    "max_tokens": 5,
    "seed": 1,
    "model": "x",
    "parallel_tool_calls": False,
    "response_format": {"type": "text"},
    "truncate_for_context_length": True,
}


@pytest.mark.parametrize("name, value", REQUEST_FIELDS.items())
def test_mistral_common_gets_no_field_of_a_request_as_a_template_argument(
    tekken, name, value
):
    def ids(args):
        body = {"messages": [{"role": "user", "content": "hi"}]}
        body["chat_template_kwargs"] = args
        return chat.build_prompt(tekken, chat.parse_chat_request(body, "m"))

    with pytest.raises(ApiError) as refused:
        ids({name: value})
    said = f"chat_template_kwargs.{name} is a setting of the renderer"
    assert refused.value.message.startswith(said)
    assert (refused.value.status, refused.value.param) == (400, "chat_template_kwargs")
    # A name that nothing reads changes nothing, as with a template.
    assert ids({"made_up": value, name: None}) == ids({})


def test_a_field_of_a_request_among_the_arguments_of_mistral_common_stops_the_start(
    tekken_folder, monkeypatch, caplog
):
    flags = ("--chat-template-args", '{"temperature": 0.2}')
    with caplog.at_level("ERROR"):
        assert _started(tekken_folder, monkeypatch, *flags, code=3) is None
    assert "--chat-template-args: temperature is a setting of the" in caplog.text


def test_an_effort_among_the_template_arguments_reaches_a_renderer_without_a_text(
    tekken,
):
    """No template says that it reads the word, so the renderer judges it."""
    body = {"messages": [{"role": "user", "content": "hi"}]}
    word = {"reasoning_effort": "high"}
    nearest = RequestDefaults(compatibility_mode="reasoning")
    req = chat.parse_chat_request({**body, **word}, "m", nearest)
    assert chat.build_prompt(tekken, req)
    assert req.adjusted == {"reasoning_effort": "off"}
    with pytest.raises(ApiError, match="this model does not think"):
        chat.build_prompt(tekken, chat.parse_chat_request({**body, **word}, "m"))
    req = chat.parse_chat_request({**body, "chat_template_kwargs": word}, "m")
    with pytest.raises(ApiError, match="this model does not think") as no:
        chat.build_prompt(tekken, req)
    assert "--compatibility-mode reasoning" in str(no.value)
    req = chat.parse_chat_request({**body, "chat_template_kwargs": word}, "m", nearest)
    assert chat.build_prompt(tekken, req)
    assert req.adjusted == {"chat_template_kwargs.reasoning_effort": "off"}


def encode(tok, text):
    return tok.encode(text, add_special_tokens=False)


def mapped_id(original):
    """The substitute for an id the validator refuses: base62 of its
    SHA-256, most significant digit first, cut to nine."""
    n = int.from_bytes(hashlib.sha256(original.encode()).digest(), "big")
    digits = ""
    while n:
        n, r = divmod(n, 62)
        digits = BASE62[r] + digits
    return digits[:9]


def tool_turn(*ids, results=None):
    """An assistant turn calling `calc` once per id, and a result per id
    (the result ids default to the call ids)."""
    calls = [
        {
            "id": i,
            "type": "function",
            "function": {"name": "calc", "arguments": '{"expr": "2+2"}'},
        }
        for i in ids
    ]
    turn = [{"role": "assistant", "content": None, "tool_calls": calls}]
    for i in ids if results is None else results:
        turn.append({"role": "tool", "tool_call_id": i, "content": "4"})
    return turn


def assemble(tok, ids):
    """The ids through the assembler as a stream that ends on eos: the
    text and the tool calls it released."""
    asm = TextAssembler(tok, prompt_tokens=[], tools=TOOLS)
    deltas = [asm.feed(TokenEvent(t, -0.1)) for t in ids]
    deltas.append(asm.feed(TokenEvent(tok.eos_token_id, -0.1, "stop")))
    text = "".join(d.content for d in deltas)
    calls = [c for d in deltas for c in d.tool_calls]
    return text, calls, deltas[-1].finish_reason


def test_the_loader_picks_the_byte_detokenizer_for_tekken(tekken):
    """A tekken checkpoint's text comes from the backend's own bytes, not
    from the tokenizer.json beside it (whose ByteLevel decoder would pick
    the BPE detokenizer, built for another tokenizer's alphabet)."""
    assert isinstance(tekken._tokenizer, RealMistralCommonBackend)
    # By name: a loader without the class picks BPE, and the name says so.
    assert type(tekken._detokenizer).__name__ == "BytePieceStreamingDetokenizer"


def test_tekken_text_round_trips(tekken):
    """Token by token, as the assembler reads it (`last_segment` after
    every token and after `finalize`): the segments and `text` are the
    original - no U+FFFD, no control bytes, no trimmed space."""
    ids = encode(tekken, TEXT)
    detok = tekken.detokenizer
    segments = []
    for t in ids:
        detok.add_token(t)
        segments.append(detok.last_segment)
    detok.finalize()
    segments.append(detok.last_segment)
    assert "".join(segments) == TEXT
    assert detok.text == TEXT and detok.tokens == ids


def test_finalize_never_raises(tekken):
    """A stream cut inside a character (the budget, a stop) is flushed as
    U+FFFD, not as an exception on the way out."""
    ids = encode(tekken, "🌊")
    assert len(ids) >= 2  # the emoji is spread over tokens
    detok = tekken.detokenizer
    detok.add_token(ids[0])
    detok.finalize()
    assert detok.text == "�"


def test_a_cut_sequence_is_held_and_an_invalid_byte_is_not(tekken):
    """A character still forming is held back; a byte no sequence can start
    comes out as U+FFFD at once, not after the next token."""
    ids = encode(tekken, "🌊")
    assert len(ids) >= 2
    detok = tekken.detokenizer
    detok.add_token(ids[0])
    assert "�" not in detok.text
    for t in ids[1:]:
        detok.add_token(t)
    assert detok.last_segment == "🌊"
    byte_piece = tekken._detokenizer.byte_piece
    invalid = next(i for i in range(len(tekken)) if byte_piece(i) == b"\xff")
    detok.add_token(invalid)
    assert detok.last_segment == "�"
    (a,) = encode(tekken, "a")
    detok.add_token(a)
    assert detok.text == "🌊�a"


def test_tool_calls_marker_reaches_the_parser(tekken):
    """`[TOOL_CALLS]` is a special token: it comes out as its text, so the
    automaton opens the tool block, and the whole call is parsed."""
    marker = tekken.convert_tokens_to_ids("[TOOL_CALLS]")
    detok = tekken.detokenizer
    detok.add_token(marker)
    assert detok.last_segment == "[TOOL_CALLS]"
    text, calls, finish = assemble(tekken, [marker, *encode(tekken, CALL)])
    assert text == "" and finish == "tool_calls"
    assert [c["function"]["name"] for c in calls] == ["calc"]
    assert json.loads(calls[0]["function"]["arguments"]) == {"expr": "2+2"}


def test_mistral_tool_ids_render_on_the_next_turn(tekken):
    """A call without an id of its own gets one the validator takes; an
    id a client sends in another form is mapped when the prompt renders,
    the same for the call and its result - on every entrance - and the
    boundary of the turn after it is found."""
    marker = tekken.convert_tokens_to_ids("[TOOL_CALLS]")
    _, calls, _ = assemble(tekken, [marker, *encode(tekken, CALL)])
    fresh = calls[0]["id"]
    assert VALID_ID.match(fresh)
    # Sent back as the call's and its result's id, it renders as it is.
    body = {
        "model": "m",
        "messages": [{"role": "user", "content": "2+2?"}, *tool_turn(fresh)],
        "tools": TOOLS,
    }
    req = chat.parse_chat_request(body, "m")
    assert chat.build_prompt(tekken, req)
    assert req.messages[1]["tool_calls"][0]["id"] == fresh
    assert req.messages[2]["tool_call_id"] == fresh

    foreign = "call_abc123def456abc123def456"
    body = {
        "model": "m",
        "messages": [{"role": "user", "content": "2+2?"}, *tool_turn(foreign)],
        "tools": TOOLS,
    }
    req = chat.parse_chat_request(body, "m")
    assert chat.build_prompt(tekken, req)
    call_id = req.messages[1]["tool_calls"][0]["id"]
    assert VALID_ID.match(call_id) and call_id == mapped_id(foreign)
    assert req.messages[2]["tool_call_id"] == call_id

    resp = responses.parse_responses_request(
        {
            "input": [
                {"type": "message", "role": "user", "content": "2+2?"},
                {
                    "type": "function_call",
                    "call_id": foreign,
                    "name": "calc",
                    "arguments": '{"expr": "2+2"}',
                },
                {"type": "function_call_output", "call_id": foreign, "output": "4"},
            ],
            "tools": TOOLS,
        },
        "m",
    )
    assert chat.build_prompt(tekken, resp.chat)
    assert resp.chat.messages[1]["tool_calls"][0]["id"] == call_id
    assert resp.chat.messages[2]["tool_call_id"] == call_id

    msg = messages.parse_messages_request(
        {
            "model": "m",
            "max_tokens": 8,
            "messages": [
                {"role": "user", "content": "2+2?"},
                {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "tool_use",
                            "id": "toolu_1",
                            "name": "calc",
                            "input": {"expr": "2+2"},
                        }
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "toolu_1",
                            "content": "4",
                        }
                    ],
                },
            ],
            "tools": [
                {"name": "calc", "input_schema": TOOLS[0]["function"]["parameters"]}
            ],
        },
        "m",
    )
    assert chat.build_prompt(tekken, msg.chat)
    assert msg.chat.messages[1]["tool_calls"][0]["id"] == mapped_id("toolu_1")
    assert msg.chat.messages[2]["tool_call_id"] == mapped_id("toolu_1")

    # The turn after the tool turn is re-rendered as a prefix for its
    # boundary; that prefix holds the tool turn, so it renders only with
    # the mapped ids on the request itself. This tokenizer version puts
    # the system prompt and the tools at the last user message, so the
    # prefix and the prompt part right after the tool results.
    body = {
        "model": "m",
        "messages": [
            {"role": "system", "content": "brief"},
            {"role": "user", "content": "2+2?"},
            *tool_turn(foreign),
            {"role": "user", "content": "and 3+3?"},
            {"role": "assistant", "content": "6"},
            {"role": "user", "content": "thanks"},
        ],
        "tools": TOOLS,
    }
    gen = chat.to_generation_request(tekken, chat.parse_chat_request(body, "m"))
    end = tekken.convert_tokens_to_ids("[/TOOL_RESULTS]")
    assert gen.tokens.index(end) + 1 in gen.boundaries


def test_a_tool_turn_may_be_followed_by_a_user_turn(tekken):
    """The turn a client sends after a tool result with text beside it:
    `assistant(tool_calls)`, `tool`, `user`. The validator takes it - the
    user's text renders as a user turn after `[/TOOL_RESULTS]` - and is
    still on the path: a tool turn that answers no call is its 400.
    Measured 2026-10-18 through this path: mistral-common 1.11.7 with
    transformers 5.17.0 takes the sequence; 1.8.4 refuses it in its
    validator (`tool` is followed by `assistant` or `tool` only), and
    transformers 5.17.0 does not load the backend below 1.11.5 at all."""
    body = {
        "model": "m",
        "messages": [
            {"role": "user", "content": "2+2?"},
            *tool_turn("abcdefghi"),
            {"role": "user", "content": "and tomorrow?"},
        ],
        "tools": TOOLS,
    }
    ids = chat.build_prompt(tekken, chat.parse_chat_request(body, "m"))
    end = tekken.convert_tokens_to_ids("[/TOOL_RESULTS]")
    after = ids[ids.index(end) + 1 :]
    turn = [
        tekken.convert_tokens_to_ids("[INST]"),
        *encode(tekken, "and tomorrow?"),
        tekken.convert_tokens_to_ids("[/INST]"),
    ]
    assert any(after[i : i + len(turn)] == turn for i in range(len(after)))

    body["messages"] = [
        {"role": "user", "content": "2+2?"},
        {"role": "tool", "tool_call_id": "abcdefghi", "content": "4"},
    ]
    with pytest.raises(ApiError) as exc:
        chat.build_prompt(tekken, chat.parse_chat_request(body, "m"))
    assert exc.value.status == 400
    assert exc.value.message.startswith("the chat template rejected the messages")


def test_mapped_tool_ids_stay_distinct_within_a_turn(tekken):
    """Within a turn no two ids fall together: parallel calls keep apart,
    a valid id keeps its place and a foreign id that would map onto it
    takes the next substitute, a later turn changes nothing earlier, a
    result whose id maps onto a call it never answered stays unpaired, and
    a result answering no call of the turn is mapped whatever its form."""

    def render(turns):
        body = {
            "model": "m",
            "messages": [{"role": "user", "content": "2+2?"}, *turns],
            "tools": TOOLS,
        }
        req = chat.parse_chat_request(body, "m")
        assert chat.build_prompt(tekken, req)
        return req.messages

    out = render(tool_turn("call_a", "call_b"))
    ids = [c["id"] for c in out[1]["tool_calls"]]
    assert len(set(ids)) == 2 and all(VALID_ID.match(i) for i in ids)
    assert [m["tool_call_id"] for m in out[2:4]] == ids

    valid = mapped_id("call_abc")
    assert VALID_ID.match(valid)
    out = render(tool_turn(valid, "call_abc"))
    ids = [c["id"] for c in out[1]["tool_calls"]]
    assert ids == [valid, mapped_id("1:call_abc")]
    assert [m["tool_call_id"] for m in out[2:4]] == ids

    longer = render(
        [
            *tool_turn(valid, "call_abc"),
            {"role": "user", "content": "again"},
            *tool_turn("call_abc"),
        ]
    )
    assert [c["id"] for c in longer[1]["tool_calls"]] == ids
    assert [m["tool_call_id"] for m in longer[2:4]] == ids
    # The next turn has its own table: the first substitute is free there.
    assert longer[5]["tool_calls"][0]["id"] == valid
    assert longer[6]["tool_call_id"] == valid

    out = render(tool_turn(valid, results=["call_abc"]))
    assert out[1]["tool_calls"][0]["id"] == valid
    assert out[2]["tool_call_id"] == mapped_id("1:call_abc")

    # A valid id on a result that answers no call of the turn: as sent, it
    # could name the substitute of a call it never answered (the validator's
    # error messages spell the mapped ids out), so it is mapped too.
    out = render(tool_turn("call_abc", results=[valid]))
    assert out[1]["tool_calls"][0]["id"] == valid
    assert out[2]["tool_call_id"] == mapped_id(valid) != valid
    out = render(tool_turn(valid, results=["abcdefghi"]))
    assert out[1]["tool_calls"][0]["id"] == valid
    assert out[2]["tool_call_id"] == mapped_id("abcdefghi")

    resp = responses.parse_responses_request(
        {
            "input": [
                {"type": "message", "role": "user", "content": "2+2?"},
                {
                    "type": "function_call",
                    "call_id": valid,
                    "name": "calc",
                    "arguments": '{"expr": "2+2"}',
                },
                {"type": "function_call_output", "call_id": "call_abc", "output": "4"},
            ],
            "tools": TOOLS,
        },
        "m",
    )
    assert chat.build_prompt(tekken, resp.chat)
    assert resp.chat.messages[1]["tool_calls"][0]["id"] == valid
    assert resp.chat.messages[2]["tool_call_id"] == mapped_id("1:call_abc")


def test_the_mistral_parser_reads_a_call_id():
    """The header may carry the id the model wrote; it is taken as is,
    an empty one is none, and a header without one parses as before."""
    assert mistral.parse_tool_call('calc[CALL_ID]abcdefghi[ARGS]{"expr": "1"}') == {
        "name": "calc",
        "arguments": {"expr": "1"},
        "id": "abcdefghi",
    }
    assert (
        mistral.parse_tool_call("calc[CALL_ID] call_x-1 [ARGS]{}")["id"] == "call_x-1"
    )
    assert "id" not in mistral.parse_tool_call("calc[CALL_ID][ARGS]{}")
    assert mistral.parse_tool_call("calc[ARGS]{}") == {"name": "calc", "arguments": {}}


def test_logprob_bytes_are_the_tekken_bytes(tekken):
    """A token that is part of a character reports the token's own bytes
    (not those of the U+FFFD its text decodes to), as a list the response
    can serialize - in `top_logprobs` too."""
    ids = encode(tekken, "🌊")
    assert len(ids) >= 2
    entries = [
        logprob_entry(
            tekken, TokenEvent(t, -0.1, top_logprobs=((t, -0.1), (ids[0], -2.0)))
        )
        for t in ids
    ]
    for entry in entries:
        assert all(isinstance(b, int) for b in entry["bytes"])
        assert entry["top_logprobs"][1]["bytes"] == entries[0]["bytes"]
        json.dumps(entry)
    assert b"".join(bytes(e["bytes"]) for e in entries) == "🌊".encode()
    assert entries[0]["bytes"] == list(tekken._detokenizer.byte_piece(ids[0]))


def test_health_names_the_detokenizer_in_use(tekken):
    """`/health.template.detokenizer` is the evidence that a tekken
    checkpoint decodes from its own byte pieces. The engine is not started:
    the health reads the loaded tokenizer, not the worker."""
    health = Served(Engine(tiny_llama()), tekken, "tiny").health()
    assert health["template"].get("detokenizer") == "BytePieceStreamingDetokenizer"


def test_a_call_id_that_is_no_string_is_the_validator_s_400(tekken):
    """A guard: an id sent as a list or an object is not mapped but left to
    mistral-common, whose validator refuses it - the client's 400, not a
    TypeError on the way there."""
    for bad in ([1, 2], {"x": 1}):
        body = {
            "model": "m",
            "messages": [{"role": "user", "content": "2+2?"}, *tool_turn(bad)],
            "tools": TOOLS,
        }
        req = chat.parse_chat_request(body, "m")
        with pytest.raises(ApiError) as exc:
            chat.build_prompt(tekken, req)
        assert exc.value.status == 400

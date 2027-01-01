"""What `beam serve` cannot do, it says before the weights: a flag, or two of
them together, that would fail later, fail every request or change nothing.
Beside each refusal stands a start that goes on to the weights."""

import json
import os
import socket

import mlx.core as mx
import pytest
from mlx.utils import tree_flatten
from tokenizers import Tokenizer
from tokenizers.models import WordLevel

from mlx_beam import cli
from mlx_beam._vendor.mlx_lm import utils
from mlx_beam.engine.proposer import load_bundled_head
from tests.stub_tokenizer import StubTokenizer
from tests.test_cli import serve_args
from tests.test_families import MUSE
from tests.test_harmony_without_reasoning import HARMONY
from tests.test_model_classes import CLASSES
from tests.test_quantized_kv import TINY_LLAMA

# The words of the real templates take more ids than the tiny model has.
LLAMA = {**TINY_LLAMA, "vocab_size": 4096, "max_position_embeddings": 8192}
# Every layer is a sliding window but the last.
GEMMA = {
    "model_type": "gemma3_text",
    "hidden_size": 64,
    "num_hidden_layers": 2,
    "intermediate_size": 128,
    "num_attention_heads": 2,
    "num_key_value_heads": 1,
    "head_dim": 64,
    "vocab_size": 4096,
    "sliding_window": 8,
    "sliding_window_pattern": 2,
}


class PlainTokenizer(StubTokenizer):
    """A model without reasoning and without a source of its template."""

    has_thinking = False
    thinking_switch = None


class AtTheWeights(Exception):
    """The start came as far as the weights."""


def free_port() -> str:
    with socket.socket() as free:
        free.bind(("127.0.0.1", 0))
        return str(free.getsockname()[1])


@pytest.fixture
def start(tmp_path, monkeypatch, caplog):
    """Runs `beam serve` up to the weights: the log's errors, or "weights" for
    a start that goes on to read them. `real`: a load that runs, where the
    others are replaced."""
    loads = {name: getattr(utils, name) for name in ("load_model", "load_tokenizer")}

    def weights(*args, **kwargs):
        raise AtTheWeights

    monkeypatch.setattr(utils, "load_model", weights)

    def run(*flags, config=LLAMA, tokenizer=None, files=None, real=None):
        folder = tmp_path / "model"
        folder.mkdir(exist_ok=True)
        (folder / "config.json").write_text(json.dumps(config))
        for name, content in (files or {}).items():
            if not isinstance(content, (bytes, str)):
                content = json.dumps(content)
            raw = content if isinstance(content, bytes) else content.encode()
            (folder / name).write_bytes(raw)
        tok = tokenizer or PlainTokenizer()
        monkeypatch.setattr(utils, "load_model", weights)
        monkeypatch.setattr(utils, "load_tokenizer", lambda *a, **k: tok)
        if real:
            monkeypatch.setattr(utils, real, loads[real])
        caplog.clear()
        argv = ["serve", "--model", str(folder), "--port", free_port(), *flags]
        try:
            code = cli.main(argv)
        except AtTheWeights:
            return "weights"
        assert code == 3
        return "\n".join(
            r.getMessage() for r in caplog.records if r.levelname == "ERROR"
        )

    return run


def test_a_plain_start_reaches_the_weights(start):
    assert start() == "weights"


# -- the defaults of a request ------------------------------------------------


@pytest.mark.parametrize("tokenizer", [MUSE, HARMONY], ids=["muse", "harmony"])
def test_a_reserve_that_leaves_a_limit_of_the_server_no_reasoning_stops_the_start(
    start, tokenizer
):
    """The reserve takes all of the limit: both values are in the message. Without a
    limit it has room."""
    limit = ["--max-completion-tokens", "512"]
    said = start("--min-response-tokens", "512", *limit, tokenizer=tokenizer)
    assert "min_response_tokens=512 (flag)" in said
    assert "max_completion_tokens=512 (flag)" in said
    assert "give max_completion_tokens at least" in said
    for flags in (
        ["--min-response-tokens", "512"],
        ["--min-response-tokens", "400", *limit],
        ["--max-reasoning-tokens", "0", "--compatibility-mode", "reasoning"],
    ):
        assert start(*flags, tokenizer=tokenizer) == "weights"


def test_a_reserve_beside_an_open_block_without_a_switch_stops_the_start(start):
    """The prompt opens the block, and no switch leaves it out: closing it takes
    of the answer's tokens, which the reserve has all of."""

    class Opens(StubTokenizer):
        thinking_switch = None

        def apply_chat_template(self, messages, add_generation_prompt=True, **kwargs):
            return [1, 2, *self.think_start_tokens][: 3 if add_generation_prompt else 2]

    limit = ["--max-completion-tokens", "512"]
    said = start("--min-response-tokens", "512", *limit, tokenizer=Opens())
    assert "the prompt opens a think block" in said
    enough = ["--min-response-tokens", "400", *limit]
    assert start(*enough, tokenizer=Opens()) == "weights"


@pytest.mark.parametrize(
    "flags, said, enough",
    [
        (["--max-context", "3"], "of the context (3)", ["--max-context", "300"]),
        (
            ["--max-prompt-tokens", "2"],
            "exceeds max_prompt_tokens (2)",
            ["--max-prompt-tokens", "200"],
        ),
        (
            ["--top-k", "4096"],
            "top_k must be below the vocabulary size 4096",
            ["--top-k", "4095"],
        ),
    ],
    ids=["context", "prompt", "top-k"],
)
@pytest.mark.parametrize("tokenizer", [MUSE, PlainTokenizer()], ids=["muse", "plain"])
def test_a_limit_that_refuses_every_request_stops_the_start(
    start, flags, said, enough, tokenizer
):
    refused = start(*flags, tokenizer=tokenizer)
    assert "every chat request that names no limit of its own" in refused
    assert said in refused
    assert start(*enough, tokenizer=tokenizer) == "weights"


def test_a_checkpoint_that_refuses_the_smallest_chat_starts(start):
    """The refusal is the template's, whatever the flags are: it may take other
    conversations, and raw completions need no template."""

    class Refuses(PlainTokenizer):
        def apply_chat_template(self, *args, **kwargs):
            raise ValueError("this template wants a system message")

    assert start("--max-context", "300", tokenizer=Refuses()) == "weights"


@pytest.mark.parametrize("value", ['"x"', "-1", "1.5", "true"])
def test_a_thinking_budget_that_is_no_count_stops_the_start(start, value):
    """Also where no chat of the server's own can show it: without a template,
    and with one that refuses the smallest chat."""

    class NoTemplate(PlainTokenizer):
        has_chat_template = False

    class Refuses(PlainTokenizer):
        def apply_chat_template(self, *args, **kwargs):
            raise ValueError("this template wants a system message")

    def said(budget: str, tokenizer) -> str:
        args = f'{{"thinking_budget": {budget}}}'
        return start("--chat-template-args", args, tokenizer=tokenizer)

    for tokenizer in (PlainTokenizer(), NoTemplate(), Refuses()):
        reason = "--chat-template-args: thinking_budget must be a whole number"
        assert reason in said(value, tokenizer)
        assert said("5", tokenizer) == "weights"


def test_a_long_system_prompt_of_the_template_is_not_every_chat(start):
    """Written where the client sends none, so a client that sends its own is
    served under a limit the template's would not fit."""

    class Prompting(PlainTokenizer):
        def apply_chat_template(self, messages, **kwargs):
            own = messages[0]["role"] == "system"
            return [1] * ((1 if own else 390) + len(messages))

    limits = (["--max-prompt-tokens", "300"], ["--max-context", "400"])
    for flags in limits:
        flags = [*flags, "--min-response-tokens", "100"]
        assert start(*flags, tokenizer=Prompting()) == "weights"
    assert "391 tokens" in start("--max-prompt-tokens", "2", tokenizer=Prompting())


def test_a_long_prompt_for_thinking_is_not_every_chat(start):
    """A client may switch thinking off, and with it what the template writes for
    it."""

    class Explains(StubTokenizer):
        thinking_switch = "enable_thinking"

        def apply_chat_template(self, messages, enable_thinking=True, **kwargs):
            return [1] * ((40 if enable_thinking else 1) + len(messages))

    assert start("--max-prompt-tokens", "30", tokenizer=Explains()) == "weights"
    assert "exceeds" in start("--max-prompt-tokens", "1", tokenizer=Explains())


def test_a_model_without_a_template_is_asked_for_a_raw_completion(start):
    class Raw(PlainTokenizer):
        has_chat_template = False

        def encode(self, text, **kwargs):
            return [1, 2, 3]

    reserve = ["--min-response-tokens", "20", "--max-context"]
    said = start(*reserve, "10", tokenizer=Raw())
    assert "the answer needs 20" in said and "every completion request" in said
    assert start(*reserve, "40", tokenizer=Raw()) == "weights"


# -- the chat template --------------------------------------------------------


def test_a_chat_template_that_is_none_stops_the_start(start, tmp_path):
    prose = tmp_path / "README.md"
    prose.write_text("How to run this model.")
    assert "no file has this name" in start("--chat-template", "chatml")
    assert "no such file" in start("--chat-template", "chatml.jinja")
    assert "is no Jinja template" in start("--chat-template", str(prose))
    assert start("--chat-template", "{{ messages }}") == "weights"


def test_a_template_file_that_cannot_be_read_is_named(start, tmp_path):
    latin = tmp_path / "latin.jinja"
    latin.write_bytes(b"{{ '\xff' }}")
    said = start("--chat-template", str(latin))
    assert said.startswith(f"--chat-template {latin}: ") and "0xff" in said


def test_a_chat_template_with_a_syntax_error_stops_the_start(start):
    class Jinja(PlainTokenizer):
        def __init__(self, text):
            super().__init__()
            self.text = text

        def apply_chat_template(self, messages, tokenize=True, **kwargs):
            from jinja2 import Environment

            text = Environment().from_string(self.text).render(messages=messages)
            return [1, 2] if tokenize else text

    broken = "{% for m in messages %}\n{{ m.content }"
    said = start("--chat-template", broken, tokenizer=Jinja(broken))
    assert "--chat-template: line 2 is no Jinja" in said
    whole = "{% for m in messages %}{{ m.content }}{% endfor %}"
    assert start("--chat-template", whole, tokenizer=Jinja(whole)) == "weights"


def test_a_template_argument_that_is_never_read_stops_the_start(start):
    """The name as a whole: this template has the text `reason` in another word."""

    def args(**kwargs):
        flags = "--chat-template-args", json.dumps(kwargs)
        return start(*flags, "--compatibility-mode", "reasoning", tokenizer=MUSE)

    assert "reason" in MUSE.chat_template
    for name in ("reason", "enable_thinkng"):
        assert f"reads no '{name}'" in args(**{name: False})
    assert args(enable_thinking=False, reasoning_effort="low") == "weights"


@pytest.mark.parametrize(
    "template, reads",
    [
        ("{% generation %}{{ tone }}{% endgeneration %}", True),
        ("{% if tone %}{% set x = 1 %}{% endif %}", True),
        ("{% set tone = 1 %}{{ tone }}{# tone #}", False),
        # No template at all: another check says so, where a flag gave it.
        ("{% unheard %}", True),
    ],
)
def test_the_names_of_a_template_are_those_it_takes_from_outside(
    start, template, reads
):
    class Tagged(PlainTokenizer):
        chat_template = template

        def __init__(self):
            super().__init__()
            self._tokenizer = self

    said = start("--chat-template-args", '{"tone": 1}', tokenizer=Tagged())
    assert (said == "weights") == reads


@pytest.mark.parametrize("name", ["chat_template.json", "processor_config.json"])
def test_an_argument_that_only_the_processor_s_template_reads_stops_the_start(
    start, name
):
    """The tokenizer's template renders a request with images too."""

    class Text(PlainTokenizer):
        chat_template = "{{ messages }}"

        def __init__(self):
            super().__init__()
            self._tokenizer = self

    files = {name: {"chat_template": "{{ add_vision_id }}"}}
    flags = ("--chat-template-args", '{"add_vision_id": true}')
    said = start(*flags, tokenizer=Text(), files=files)
    assert "reads no 'add_vision_id'" in said


# -- the KV cache -------------------------------------------------------------


@pytest.mark.parametrize(
    "profile, said",
    [
        ({"bit": 8}, "no 'bit'"),
        ({"bits": 8, "group": 32}, "no 'group'"),
        ([{"layer_idx": 0, "bits": 8, "groupsize": 32}], "no 'groupsize'"),
        ({"bits": 8.0}, "bits must be one of (4, 8)"),
        ({"bits": 8, "group_size": 64.0}, "group_size must be one of (32, 64, 128)"),
        ({"bits": 8, "layers": {"2": 4}}, "names layer 2"),
        ([{"layer_idx": 99, "bits": 8}], "names layer 99"),
        ({"layers": {"-1": 8}}, "names layer -1"),
    ],
)
def test_a_kv_profile_that_says_nothing_to_this_model_stops_the_start(
    start, tmp_path, profile, said
):
    file = tmp_path / "kv.json"
    file.write_text(json.dumps(profile))
    assert said in start("--kv-bits", str(file))


@pytest.mark.parametrize(
    "profile",
    [
        {"bits": 8, "group_size": 64, "layers": {"1": 4, "0": None}},
        [{"layer_idx": 1, "bits": 4, "group_size": 64}],
        [],
    ],
)
def test_a_kv_profile_for_layers_the_model_has_starts(start, tmp_path, profile):
    file = tmp_path / "kv.json"
    file.write_text(json.dumps(profile))
    assert start("--kv-bits", str(file)) == "weights"


def test_a_kv_profile_that_lists_a_sliding_window_too_starts(start, tmp_path):
    """Packages ship lists of every layer; the window's keep their precision and
    /health says so. Bits for windows alone would quantize nothing."""
    file = tmp_path / "kv.json"
    file.write_text(json.dumps({"layers": {"0": 4, "1": 8}}))
    assert start("--kv-bits", str(file), config=GEMMA) == "weights"
    file.write_text(json.dumps({"layers": {"0": 4}}))
    assert "sliding window" in start("--kv-bits", str(file), config=GEMMA)


def family(name, **sizes):
    """A tiny model of a family whose configuration names no width of a head."""
    return {
        **LLAMA,
        "model_type": name,
        "head_dim": None,
        "num_attention_heads": 2,
        "num_key_value_heads": 2,
        **sizes,
    }


@pytest.mark.parametrize(
    "config, flags, width, way",
    [
        (
            family("phi3", hidden_size=192),
            ["--kv-bits", "8"],
            "96",
            "set --kv-group-size 32, or leave --kv-bits out",
        ),
        (
            family("qwen2", hidden_size=128),
            ["--kv-bits", "8", "--kv-group-size", "128"],
            "64",
            "set --kv-group-size 64, or leave --kv-bits out",
        ),
        (
            family("qwen2", hidden_size=80),
            ["--kv-bits", "8"],
            "40",
            "and no other does; leave --kv-bits out",
        ),
    ],
)
def test_groups_the_heads_of_the_model_do_not_fill_stop_the_start(
    start, config, flags, width, way
):
    said = start(*flags, config=config)
    assert f"does not divide the {width} values" in said and way in said
    assert start(config=config) == "weights"


def test_bits_no_layer_can_take_stop_the_start_before_the_weights(start):
    latent = CLASSES["glm4_moe_lite"]["cfg"]
    assert "MLA latent cache" in start("--kv-bits", "8", config=latent)
    assert start(config=latent) == "weights"


# -- flags that change nothing ------------------------------------------------


@pytest.mark.parametrize(
    "idle, partner",
    [
        (["--kv-group-size", "32"], ["--kv-bits", "8"]),
        (["--max-lookup-tokens", "8"], ["--lookup"]),
        (["--min-lookup-match", "4"], ["--lookup"]),
        (
            ["--prefill-step-size", "4096", "--prefill-slice", "512"],
            ["--prefill-slice", "4096"],
        ),
        (["--prompt-cache-save-seconds", "4"], ["--prompt-cache-dir"]),
        (["--prompt-cache-disk-bytes", "4096"], ["--prompt-cache-dir"]),
    ],
    ids=lambda flags: flags[0],
)
def test_a_flag_without_its_partner_stops_the_start(start, tmp_path, idle, partner):
    if partner == ["--prompt-cache-dir"]:
        partner = [*partner, str(tmp_path / "cache")]
    said = start(*idle)
    assert f"{idle[0]} {idle[1]} has no effect without" in said
    assert partner[0] in said and f"leave {idle[0]} out" in said
    assert start(*idle, *partner) == "weights"


def test_the_exact_verify_takes_one_request_at_a_time(start):
    for drafts in ([], ["--lookup"]):
        exact = *drafts, "--exact-verify", "on"
        for flag in ("--decode-concurrency", "--prompt-concurrency"):
            said = start(*exact, flag, "2")
            assert f"runs one request at a time, and {flag} 2 asks for more" in said
            assert "--exact-verify auto" in said
            assert start(*exact, flag, "1") == "weights"
            assert start(*drafts, flag, "2") == "weights"
        assert start(*exact, "--decode-concurrency", "auto") == "weights"


def test_a_flag_that_asks_for_what_is_so_anyway_starts(start):
    assert start("--exact-verify", "off") == "weights"
    assert start("--kv-prefill", "exact") == "weights"
    assert start("--kv-prefill", "auto") == "weights"
    assert start("--max-draft-tokens", "3") == "weights"
    flags = "--prefill-step-size", "2048", "--prefill-slice", "512"
    assert start(*flags) == "weights" == start("--prefill-slice", "4096")
    assert "--draft-model" in start("--max-draft-tokens", "5")


def test_a_limit_of_a_call_has_an_effect_beside_the_automatic_slice(start):
    assert start("--prefill-step-size", "4096") == "weights"
    for size in ("auto", "512", "4096"):
        flags = "--prefill-step-size", "128", "--prefill-slice", size
        assert start(*flags) == "weights"


@pytest.mark.parametrize(
    "flags, said",
    [
        (["--max-reasoning-tokens", "100"], "--max-reasoning-tokens: this model does"),
        (
            ["--chat-template-args", '{"enable_thinking": false}'],
            "--chat-template-args enable_thinking: this model does",
        ),
        (
            ["--use-default-chat-template"],
            "--use-default-chat-template: this model has",
        ),
    ],
)
def test_a_flag_that_only_this_model_makes_idle_is_in_the_log(
    start, caplog, flags, said
):
    """A launcher sets such a flag for every model alike, so the start goes on."""
    nearest = ("--compatibility-mode", "reasoning")
    with caplog.at_level("INFO"):
        assert start(*flags) == "weights"
        assert f"no effect here: {said}" in caplog.text
        assert start(*flags[:2], *nearest, tokenizer=MUSE) == "weights"
        assert "does not think" not in caplog.text


# -- what an empty shell variable gives ---------------------------------------


@pytest.mark.parametrize(
    "flag",
    [
        "--model",
        "--model-alias",
        "--host",
        "--api-key",
        "--allowed-hosts",
        "--chat-template",
        "--kv-bits",
        "--draft-model",
        "--prompt-cache-dir",
    ],
)
@pytest.mark.parametrize("value", ["", "  "], ids=["empty", "blank"])
def test_an_empty_value_is_not_the_same_as_no_flag(flag, value, capsys):
    argv = ["serve", "--model", "/no/such/folder", flag, value]
    with pytest.raises(SystemExit) as refused:
        cli.main(argv)
    assert refused.value.code == 2
    assert f"argument {flag}: must not be empty" in capsys.readouterr().err


@pytest.mark.parametrize("port", ["0", "65536"])
def test_a_port_that_is_none_is_refused(port, capsys):
    with pytest.raises(SystemExit):
        cli.main(["serve", "--model", "/no/such/folder", "--port", port])
    assert "argument --port: must be at" in capsys.readouterr().err


@pytest.mark.parametrize("value", ["inf", "nan"])
def test_a_save_budget_without_an_end_is_refused(value, capsys):
    with pytest.raises(SystemExit):
        serve_args("--prompt-cache-save-seconds", value)
    assert "must be a finite number" in capsys.readouterr().err


# -- the checkpoint -----------------------------------------------------------


def test_a_model_no_class_serves_stops_the_start(start):
    assert "Model type nobody not supported" in start(config={"model_type": "nobody"})
    # A size the class needs is missing.
    assert "no model can be built" in start(config={"model_type": "llama"})


def test_the_checks_ask_the_model_as_it_is_served(tmp_path):
    """Some forwards take another path while the model is in training."""
    (tmp_path / "config.json").write_text(json.dumps(LLAMA))
    model = cli.model_without_weights(tmp_path, trust_remote_code=False)
    assert not [m for m in model.modules() if m.training]


def test_code_of_the_checkpoint_stops_the_start_without_the_consent(start):
    own = {**LLAMA, "model_file": "own.py"}
    said = start(config=own)
    assert "own.py" in said and "--trust-remote-code" in said
    assert start("--trust-remote-code", config=own) == "weights"


@pytest.mark.parametrize(
    "config, files, flags",
    [
        ({"model_type": "NAME"}, {}, []),
        ({"model_file": "NAME"}, {}, []),
        ({"mtp_file": "NAME"}, {}, ["--draft-model", "bundled"]),
        ({"mtp_file": ["NAME"]}, {}, ["--draft-model", "bundled"]),
    ],
    ids=["model_type", "model_file", "mtp_file", "mtp_file-list"],
)
@pytest.mark.parametrize("name", ["\x1b[31mred\nERROR forged", "x" * 100_000])
def test_a_name_in_a_checkpoint_writes_no_line_of_its_own(
    start, config, files, flags, name
):
    """Into the log or onto the terminal; and it does not fill them."""
    config = {k: name if v == "NAME" else [name] for k, v in config.items()}
    said = start(*flags, config={**LLAMA, **config}, files=files)
    assert said != "weights" and said.isprintable() and len(said) <= 2010


def test_json_of_another_shape_stops_the_start_with_a_reason(start):
    assert "no model can be built" in start(config={"model_type": ["llama"]})


GENERATION = "generation_config.json"
WAY_OUT = "; replace the file with a corrected file, or with one that holds {} to"


@pytest.mark.parametrize(
    "content",
    ["{oops", "", [1], b'{"a": "\xff"}'],
    ids=["broken", "empty", "list", "latin-1"],
)
def test_a_broken_generation_config_is_not_blamed_on_config_json(start, content):
    said = start(files={GENERATION: content})
    assert f"/{GENERATION} " in said and "/config.json" not in said
    assert WAY_OUT in said
    assert start(files={GENERATION: "{}"}) == "weights"


@pytest.mark.parametrize("target", ["gone.json", GENERATION], ids=["gone", "itself"])
def test_a_link_to_nothing_is_not_the_same_as_no_file(start, tmp_path, target):
    assert start() == "weights"
    link = tmp_path / "model" / GENERATION
    link.symlink_to(target)
    said = start()
    assert f"/{GENERATION} is a link to nothing; replace the link, not its" in said
    link.unlink()
    assert start(files={GENERATION: "{}"}) == "weights"


@pytest.mark.parametrize(
    "made, reason",
    [
        ("folder", "is no file"),
        pytest.param(
            "locked",
            "cannot be read: Permission denied",
            marks=pytest.mark.skipif(os.geteuid() == 0, reason="root reads all"),
        ),
    ],
)
def test_a_generation_config_that_cannot_be_opened_stops_the_start(
    start, tmp_path, made, reason
):
    assert start() == "weights"
    file = tmp_path / "model" / GENERATION
    if made == "folder":
        file.mkdir()
    else:
        file.write_text("{}")
        file.chmod(0)
    assert f"/{GENERATION} {reason}{WAY_OUT}" in start()


@pytest.mark.parametrize(
    "key, value",
    [
        ("eos_token_id", "</s>"),
        ("eos_token_id", ""),
        ("eos_token_id", ["</s>"]),
        ("eos_token_id", [2, None]),
        ("eos_token_id", {"id": 2}),
        ("eos_token_id", True),
        ("eos_token_id", False),
        ("eos_token_id", -1),
        ("eos_token_id", [2, -1]),
        ("do_sample", "false"),
        ("do_sample", 0),
    ],
)
def test_a_value_without_a_clear_meaning_stops_the_start(start, key, value):
    said = start(files={GENERATION: {key: value}})
    assert f"/{GENERATION}: {key} is {value!r}, not " in said
    assert WAY_OUT in said


def test_an_end_token_beyond_the_vocabulary_stops_the_start(start):
    size = LLAMA["vocab_size"]
    for ends in (size, [2, size]):
        said = start(files={GENERATION: {"eos_token_id": ends}})
        assert f"/{GENERATION}: eos_token_id {size} is no token id of this" in said
        assert f"has {size}{WAY_OUT}" in said
    assert start(files={GENERATION: {"eos_token_id": size - 1}}) == "weights"


@pytest.mark.parametrize(
    "ends, said",
    [
        ("</s>", "eos_token_id is '</s>', not a token id"),
        ([2, None], "eos_token_id is [2, None], not a token id"),
        (True, "eos_token_id is True, not a token id"),
        (-1, "eos_token_id is -1, not a token id"),
        ([2, LLAMA["vocab_size"]], "is no token id of this model"),
    ],
)
def test_an_end_token_of_the_config_that_is_none_stops_the_start(start, ends, said):
    """Unless the generation config names others, which come first."""
    config = {**LLAMA, "eos_token_id": ends}
    refused = start(config=config)
    assert "/config.json: eos_token_id " in refused and said in refused
    assert f"; correct it, or name the end tokens in {GENERATION}" in refused
    assert start(config=config, files={GENERATION: {"eos_token_id": 2}}) == "weights"


def test_end_tokens_of_the_config_that_are_some_or_none_start(start):
    for ends in (None, [], 0, 2, [2, LLAMA["vocab_size"] - 1]):
        assert start(config={**LLAMA, "eos_token_id": ends}) == "weights"


@pytest.mark.parametrize(
    "key, value, allowed",
    [
        ("temperature", 3.0, "0.0 to 2.0"),
        ("temperature", "warm", "0.0 to 2.0"),
        ("top_k", 10**400, "-1 to any"),
    ],
    ids=["range", "text", "beyond-a-float"],
)
def test_a_sampling_value_no_request_may_have_stops_the_start(
    start, key, value, allowed
):
    said = start(files={GENERATION: {key: value}})
    refusal = f"/{GENERATION}: {key} is {value!r}; a request may use {allowed}"
    assert refusal + WAY_OUT in said


@pytest.mark.parametrize(
    "content",
    [
        {},
        {"eos_token_id": None, "do_sample": None},
        {"eos_token_id": 2, "do_sample": True, "temperature": 0.7},
        {"eos_token_id": [2, 3], "do_sample": False},
        {"eos_token_id": [], "max_length": "a key that nobody reads"},
        # No JSON, but as the library of the authors writes and reads it.
        '{"max_time": Infinity, "temperature": 0.7}',
    ],
)
def test_a_generation_config_that_can_be_read_starts(start, content):
    assert start(files={GENERATION: content}) == "weights"


@pytest.mark.parametrize(
    "name, content",
    [
        ("tokenizer_config.json", "{oops"),
        ("tokenizer_config.json", "[]"),
        ("special_tokens_map.json", "[]"),
        ("tokenizer.json", "[]"),
        ("tokenizer.json", "{}"),
    ],
)
def test_a_broken_file_of_the_tokenizer_stops_the_start(start, name, content):
    """With its name where it holds no JSON object."""
    files = {
        "tokenizer_config.json": {"tokenizer_class": "PreTrainedTokenizerFast"},
        "tokenizer.json": Tokenizer(WordLevel({"a": 0}, unk_token="a")).to_str(),
    }
    said = start(files={**files, name: content}, real="load_tokenizer")
    assert said.startswith("tokenizer: ")
    assert name in said or content == "{}"


@pytest.mark.parametrize(
    "stated, ends",
    [(0, {0}), ([0, 3], {0, 3}), (None, {2}), ([], {2})],
    ids=["zero", "list", "null", "empty"],
)
def test_the_end_token_of_the_generation_config_comes_first(tmp_path, stated, ends):
    """Zero is an id like any other; without one, config.json has the word."""
    contents = {
        "config.json": {**LLAMA, "eos_token_id": 2},
        GENERATION: {"eos_token_id": stated},
        "tokenizer_config.json": {"tokenizer_class": "PreTrainedTokenizerFast"},
        "tokenizer.json": json.loads(
            Tokenizer(WordLevel({"a": 0}, unk_token="a")).to_str()
        ),
    }
    for name, content in contents.items():
        (tmp_path / name).write_text(json.dumps(content))
    config = cli.read_config(tmp_path)
    tokenizer = utils.load_tokenizer(tmp_path, eos_token_ids=config["eos_token_id"])
    assert tokenizer.eos_token_ids == ends


FP8 = {"quant_method": "compressed-tensors", "format": "float-quantized"}


@pytest.mark.parametrize(
    "config, files, said",
    [
        ({"quantization_config": FP8}, {}, "format 'float-quantized'"),
        ({"text_config": {"quantization_config": FP8}}, {}, "format 'float-quantized'"),
        (
            {"quantization_config": {"quant_method": "modelopt", "quant_algo": "FP8"}},
            {},
            "quant_algo: FP8",
        ),
        (
            {},
            {
                "hf_quant_config.json": {
                    "quant_method": "modelopt",
                    "quantization": {"quant_algo": "FP8"},
                }
            },
            "quant_algo: FP8",
        ),
        ({}, {"hf_quant_config.json": "{oops"}, "hf_quant_config.json is not JSON"),
        (
            {"quantization_config": {"quant_method": "awq", "bits": 8}},
            {},
            "awq with 8 bits; only 4 are supported",
        ),
        (
            {"quantization_config": {"quant_method": "gptq", "bits": 3}},
            {},
            "gptq with 3 bits; only 4 are supported",
        ),
        (
            {"quantization_config": {"quant_method": "gptq", "desc_act": True}},
            {},
            "gptq with desc_act",
        ),
        ({"quantization_config": {"bits": 4}}, {}, "names no quant_method"),
    ],
)
def test_a_format_the_load_cannot_read_stops_the_start(start, config, files, said):
    refused = start(config={**LLAMA, **config}, files=files)
    assert "beam cannot read the weights" in refused and said in refused


@pytest.mark.parametrize(
    "stated, said",
    [
        ("4bit", "no group_size and no bits"),
        ({}, "no group_size and no bits"),
        (False, "no group_size and no bits"),
        ({"group_size": 64}, "no bits"),
        ({"bits": 4}, "no group_size"),
    ],
)
def test_a_quantization_without_its_sizes_stops_the_start(start, stated, said):
    refused = start(config={**LLAMA, "quantization": stated})
    assert refused.endswith(f"/config.json: quantization has {said}")


@pytest.mark.parametrize(
    "config",
    [
        {"quantization_config": {**FP8, "format": "nvfp4-pack-quantized"}},
        # The load reads the sizes from the tensors, whatever stands here.
        {"quantization": {"group_size": None, "bits": "4"}},
        {"quantization_config": {"quant_method": "awq", "bits": 4}},
        {"quantization_config": {"quant_method": "bitnet"}},
        # The model's `sanitize` may unpack it, which only the load can tell.
        {"quantization_config": {"quant_method": "fp8"}},
        # An MLX conversion may keep what its source said.
        {"quantization_config": FP8, "quantization": {"group_size": 64, "bits": 4}},
        {"quantization_config": None},
    ],
)
def test_a_format_the_load_may_read_starts(start, config):
    assert start(config={**LLAMA, **config}) == "weights"


INDEX = "model.safetensors.index.json"


@pytest.mark.parametrize(
    "name, text",
    [
        ("config.json", "{oops"),
        ("config.json", "[]"),
        (INDEX, "{oops"),
        (INDEX, "[]"),
        (INDEX, '{"weight_map": []}'),
        (INDEX, '{"weight_map": {"mtp.a": ["x"]}}'),
        (INDEX, '{"weight_map": {"mtp.a": null}}'),
        ("config.json", '{"a":' + "[" * 100_000),
    ],
    ids=lambda value: value[:20],
)
def test_a_broken_file_is_named_and_so_is_the_flag_that_needs_it(start, name, text):
    said = start("--draft-model", "bundled", files={name: text})
    assert name in said
    assert name == "config.json" or said.startswith("--draft-model bundled: ")


def test_a_draft_file_that_is_no_name_stops_the_start(start):
    said = start("--draft-model", "bundled", config={**LLAMA, "mtp_file": 7})
    assert said.endswith("config.json: mtp_file is of type int, not a file name")


@pytest.mark.parametrize(
    "named",
    [
        {"auto_map": {"AutoTokenizer": ["tokenization_own.Tok", None]}},
        {"auto_map": {"AutoTokenizer": ["org/repo--tokenization_own.Tok", None]}},
        {"auto_map": ["tokenization_own.Tok", "tokenization_own.TokFast"]},
        {"auto_map": None, "fast_tokenizer_files": None},
        {"auto_map": {"AutoTokenizer": ["", None]}, "fast_tokenizer_files": [""]},
        {"fast_tokenizer_files": ["tokenizer.json", "tokenizer.4.0.0.json"]},
        {"auto_map": 5, "fast_tokenizer_files": {"a": [1]}},
    ],
)
def test_a_tokenizer_that_names_files_of_its_own_starts(start, named):
    """Also code of another repository of the Hub, which has a form of its own."""
    assert start(files={"tokenizer_config.json": named}) == "weights"
    assert start(config={**LLAMA, **named}) == "weights"


OUTSIDE = [
    "../other.safetensors",
    "mtp/../../other.safetensors",
    "folder/../other.safetensors",
    "/other.safetensors",
]


@pytest.mark.parametrize("name", OUTSIDE)
def test_a_file_outside_the_checkpoint_is_not_read(start, tmp_path, name):
    """The name is refused before a file is looked for: it is there."""
    if name.startswith("/"):
        name = str(tmp_path / name[1:])
    (tmp_path / "other.safetensors").write_bytes(b"x")
    (tmp_path / "folder").mkdir()
    (tmp_path / "model").mkdir()
    (tmp_path / "model" / "folder").symlink_to(tmp_path / "folder")
    outside = f"names a file outside the checkpoint, {name!r}"
    head = ("--draft-model", "bundled")
    assert outside in start(*head, config={**LLAMA, "mtp_file": name})
    files = {INDEX: {"weight_map": {"mtp.fc.weight": name}}}
    assert outside in start(*head, files=files)
    named = {"fast_tokenizer_files": ["tokenizer.json", name]}
    files = {"tokenizer_config.json": named}
    assert f"tokenizer_config.json: fast_tokenizer_files {outside}" in start(
        files=files
    )
    # Code that is not the checkpoint's, whose own the flag trusts.
    for ref in (f"{name}.Tok", f"org/repo--{name}.Tok", f"{name}--own.Tok"):
        files = {"tokenizer_config.json": {"auto_map": {"AutoTokenizer": [None, ref]}}}
        said = start("--trust-remote-code", files=files)
        assert "tokenizer_config.json: auto_map names a file outside" in said
        config = {**LLAMA, "auto_map": {"AutoConfig": ref}}
        files = {"tokenizer_config.json": {}}
        said = start("--trust-remote-code", config=config, files=files)
        assert "tokenizer: config.json: auto_map names a file outside" in said
    own = {**LLAMA, "model_file": name}
    assert outside in start("--trust-remote-code", config=own)


def test_a_tokenizer_with_code_of_its_own_is_refused_and_nobody_is_asked(
    start, monkeypatch
):
    """transformers has no class for it, and would ask on the terminal."""
    asked = []
    monkeypatch.setattr("builtins.input", lambda text="": asked.append(text) or "n")
    own = {"AutoTokenizer": ["tokenization_own.OwnTokenizer", None]}
    named = {"tokenizer_class": "OwnTokenizer", "auto_map": own}
    config = {**LLAMA, "model_type": "xverse"}
    files = {"tokenizer_config.json": named}
    said = start(config=config, files=files, real="load_tokenizer")
    assert asked == []
    assert said.startswith("tokenizer: ") and "--trust-remote-code" in said


def test_a_model_path_that_is_not_there_stops_the_start(caplog):
    argv = ["serve", "--model", "/no/such/folder", "--port", free_port()]
    assert cli.main(argv) == 3
    assert "--model /no/such/folder: no such folder" in caplog.text


def test_a_checkpoint_without_a_draft_head_stops_the_start(start):
    index = {"weight_map": {"model.embed_tokens.weight": "model.safetensors"}}
    files = {"model.safetensors.index.json": index}
    assert "bundles no draft head" in start("--draft-model", "bundled", files=files)


def test_the_draft_head_is_missed_before_the_weights_are_fetched(
    tmp_path, monkeypatch, caplog
):
    fetched = []
    snapshot = tmp_path / "snapshots" / ("1" * 40)
    snapshot.mkdir(parents=True)

    def fetch(repo, *, allow_patterns, **kwargs):
        fetched.extend(allow_patterns)
        (snapshot / "config.json").write_text(json.dumps(LLAMA))
        return str(snapshot)

    monkeypatch.setattr(utils, "snapshot_download", fetch)
    argv = ["serve", "--model", "org/model", "--draft-model", "bundled"]
    assert cli.main([*argv, "--port", free_port()]) == 3
    assert "bundles no draft head" in caplog.text
    assert "config.json" in fetched
    assert not [pattern for pattern in fetched if "safetensors" in pattern]


def head_checkpoint(folder, family):
    """A checkpoint of the family with a random draft head, and its model."""
    from tests.test_model_classes import tiny
    from tests.test_speculative import (
        nextn_checkpoint,
        synthetic_head_checkpoint,
        tiny_qwen35,
    )

    if family == "glm4_moe_lite":
        model = tiny(family)
        nextn_checkpoint(folder, model)
    else:
        model = tiny_qwen35()
        synthetic_head_checkpoint(folder, model, "beam")
    return model


@pytest.mark.parametrize("family", ["qwen3_5", "glm4_moe_lite"])
def test_the_draft_head_needs_no_weights_of_the_model(tmp_path, family):
    """The start loads it first: it is the head that the loaded model gives."""
    model = head_checkpoint(tmp_path, family)
    bare = cli.model_without_weights(tmp_path, trust_remote_code=False)
    head, about = load_bundled_head(bare, tmp_path)
    expected, expected_about = load_bundled_head(model, tmp_path)
    assert about == expected_about
    weights = dict(tree_flatten(head.parameters()))
    others = dict(tree_flatten(expected.parameters()))
    assert weights.keys() == others.keys()
    assert all(mx.array_equal(w, others[k]).item() for k, w in weights.items())


def test_a_head_that_cannot_be_loaded_stops_the_start_before_the_weights(
    tmp_path, start, monkeypatch, caplog
):
    head_checkpoint(tmp_path, "qwen3_5")
    monkeypatch.setattr(utils, "load_tokenizer", lambda *a, **k: PlainTokenizer())
    argv = ["serve", "--model", str(tmp_path), "--port", free_port()]
    argv += ["--draft-model", "bundled"]
    with pytest.raises(AtTheWeights):
        cli.main(argv)
    head = tmp_path / "mtp" / "weights.safetensors"
    head.write_bytes(head.read_bytes()[:-8] + b"\0" * 8)
    assert cli.main(argv) == 3
    said = "--draft-model bundled: mtp/weights.safetensors has sha256"
    assert said in caplog.text


@pytest.mark.parametrize("content", [b"no tensors in here", b""])
def test_a_head_that_is_no_safetensors_stops_the_start(start, content):
    config = {**LLAMA, "mtp_file": "mtp.safetensors"}
    files = {"mtp.safetensors": content}
    said = start("--draft-model", "bundled", config=config, files=files)
    assert said.startswith("--draft-model bundled: ")


@pytest.mark.parametrize(
    "files",
    [{}, {"model.safetensors": b"no tensors in here"}, {"model.safetensors": b""}],
    ids=["none", "broken", "empty"],
)
def test_weights_that_do_not_load_end_the_start_in_one_line(start, files):
    said = start(files=files, real="load_model")
    assert said.startswith("--model ") and "the weights do not load: " in said


def test_a_cache_the_store_on_disk_does_not_carry_stops_the_start(
    start, tmp_path, monkeypatch
):
    from mlx_beam.engine import persist

    folder = str(tmp_path / "cache")
    assert start("--prompt-cache-dir", folder) == "weights"
    monkeypatch.setattr(persist, "unsupported", lambda caches: ["OddCache"])
    said = start("--prompt-cache-dir", folder)
    assert "--prompt-cache-dir" in said and "OddCache" in said
    assert start() == "weights"


def test_a_model_without_a_batch_form_stops_the_start_before_the_weights(start):
    from tests.test_model_classes_text import LLAMA4

    assert "this model cannot" in start(config=LLAMA4)


def test_a_model_that_cannot_take_drafts_back_refuses_them_before_the_weights(start):
    """A recurrent layer that records nothing to go back from; without drafts
    the model is served."""
    from tests.test_model_classes_text import OLMO_HYBRID

    said = start("--lookup", config=OLMO_HYBRID)
    assert said.startswith("--lookup: ") and "does not support the speculative" in said
    assert start(config=OLMO_HYBRID) == "weights"

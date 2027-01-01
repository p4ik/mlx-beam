"""A reasoning budget of 0 is thinking off: `count_tokens` counts the prompt that runs
then, and the context has to hold that one alone."""

import threading

import pytest

from mlx_beam._vendor.mlx_lm.models import llama
from mlx_beam.api.defaults import RequestDefaults
from mlx_beam.engine import Engine
from mlx_beam.server import BeamServer, Served
from tests.test_families import HARMONY, MUSE
from tests.test_mistral_system_prompt import THINK, served, template_with
from tests.test_quantized_kv import TINY_LLAMA
from tests.test_request_fields import (
    CHAT,
    COUNT,
    MESSAGES,
    RESPONSES,
    TURNS,
    post,
    refusal,
    tokenizer,
)
from tests.test_thinking_default import Frontend, turn

ENABLED = {"thinking": {"type": "enabled"}}
ZERO = {"thinking": {"type": "enabled", "budget_tokens": 0}}
# Each way to a budget of 0: the fields of the request, and the flags of the server.
WAYS = {
    "request": (ZERO, {}),
    "argument": ({"chat_template_kwargs": {"thinking_budget": 0}}, {}),
    "flag": ({}, {"max_reasoning_tokens": 0}),
    "server argument": ({}, {"chat_template_args": {"thinking_budget": 0}}),
}
EACH_WAY = pytest.mark.parametrize("fields, flags", WAYS.values(), ids=WAYS)

# As Qwen3 writes it, longer without thinking, and with instructions for thinking.
CLOSED = TURNS + "<think>{% if enable_thinking is false %} </think>{% endif %}"
INSTRUCTED = (
    "{% if enable_thinking is not false %}think high high high {% endif %}" + CLOSED
)
OWN = {"system": "Be brief."}


@pytest.fixture(scope="module")
def engine():
    """One that takes each token of a Mistral vocabulary."""
    sizes = {**TINY_LLAMA, "vocab_size": 1 << 17}
    engine = Engine(llama.Model(llama.ModelArgs(**sizes)), max_context=512).start()
    yield engine
    engine.stop()


@pytest.fixture
def start(engine):
    started = []

    def serve(tok, frontend=None, **flags) -> BeamServer:
        defaults = RequestDefaults.resolve(flags=flags)
        running = Served(engine, tok, "tiny", defaults=defaults, frontend=frontend)
        httpd = BeamServer(running, port=0)
        threading.Thread(target=httpd.serve_forever, args=(0.01,), daemon=True).start()
        started.append(httpd)
        return httpd

    yield serve
    for httpd in started:
        httpd.shutdown()


@pytest.fixture(scope="module")
def mistral(tmp_path_factory):
    """A model that the system prompt of its maker makes think."""
    folder, template = tmp_path_factory.mktemp("mistral"), template_with(repr(THINK))
    with pytest.MonkeyPatch.context() as patch:
        return served(folder, patch, template=template).tokenizer


def said(**fields) -> dict:
    return {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 1, **fields}


def count(server, body: dict) -> int:
    status, out = post(server, COUNT, body)
    assert status == 200, out
    return out["input_tokens"]


def ran(server, body: dict) -> int:
    """The length of the prompt that the answer names."""
    status, out = post(server, MESSAGES, body)
    assert status == 200, out
    usage = out["usage"]
    parts = ("input_tokens", "cache_read_input_tokens", "cache_creation_input_tokens")
    return sum(usage[part] for part in parts)


@EACH_WAY
@pytest.mark.parametrize("template", [CLOSED, INSTRUCTED], ids=["closed", "instructed"])
def test_the_prompt_that_runs_is_counted(start, template, fields, flags):
    server = start(tokenizer(template), **flags)
    off = count(server, said(thinking={"type": "disabled"}))
    assert count(server, said(**fields)) == ran(server, said(**fields)) == off
    # A request that asks for thinking lifts the budget of the server.
    thinks = count(server, said(**ENABLED))
    assert thinks == ran(server, said(**ENABLED)) != off


@EACH_WAY
@pytest.mark.parametrize("own", [{}, OWN], ids=["maker's prompt", "own prompt"])
def test_the_prompt_of_mistral_that_runs_is_counted(start, mistral, own, fields, flags):
    server = start(mistral, **flags)
    off = count(server, said(**own, thinking={"type": "disabled"}))
    assert count(server, said(**own, **fields)) == off
    assert ran(server, said(**own, **fields)) == off
    thinks = count(server, said(**own, **ENABLED))
    assert thinks == ran(server, said(**own, **ENABLED)) > off


@EACH_WAY
def test_a_prompt_with_an_image_is_counted_as_it_runs(start, fields, flags):
    tok = tokenizer(INSTRUCTED)
    server = start(tok, Frontend(tok), **flags)
    body = {**said(**fields), "messages": [turn(MESSAGES, image=True)]}
    off = count(server, {**body, "thinking": {"type": "disabled"}})
    assert count(server, body) == ran(server, body) == off


ASKED = {
    CHAT: said(enable_thinking=True, max_reasoning_tokens=0),
    MESSAGES: said(**ZERO),
    RESPONSES: {
        "input": "hi",
        "max_output_tokens": 1,
        "enable_thinking": True,
        "max_reasoning_tokens": 0,
    },
}


@pytest.mark.parametrize("url", ASKED)
@pytest.mark.parametrize("model", ["instructed", "mistral"])
def test_the_context_has_to_hold_only_the_prompt_that_runs(
    start, mistral, monkeypatch, url, model
):
    tok = mistral if model == "mistral" else tokenizer(INSTRUCTED)
    server = start(tok)
    off = count(server, said(thinking={"type": "disabled"}))
    monkeypatch.setattr(server.served.engine, "max_context", off + 1)
    status, out = post(server, url, ASKED[url])
    assert status == 200, out
    assert "leaves 0 of the context" in refusal(server, MESSAGES, said(**ENABLED))


@pytest.mark.parametrize(
    "tok",
    [HARMONY, MUSE, tokenizer(TURNS + "<think>")],
    ids=["harmony", "muse", "opened"],
)
@EACH_WAY
def test_a_model_that_cannot_stop_thinking_is_counted_as_without_a_budget(
    start, tok, fields, flags
):
    assert count(start(tok, **flags), said(**fields)) == count(start(tok), said())


def test_a_level_that_the_model_lacks_is_refused_beside_a_budget_of_zero(start):
    """The budget changes the prompt, not what the request says."""
    server = start(tokenizer(CLOSED))
    body = said(**ZERO, output_config={"effort": "high"})
    for url in (COUNT, MESSAGES):
        assert "output_config.effort: high is a level" in refusal(server, url, body)

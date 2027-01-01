"""The system prompt of the maker for a chat without one, where mistral-common renders:
through the start and the prompt path of the server, over the real backend."""

import json
from datetime import date, datetime, time, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
from transformers.utils import chat_template_utils

from mlx_beam.api import chat
from mlx_beam.api.reasoning import always_thinks, can_stop_thinking
from mlx_beam.api.text import TextAssembler
from mlx_beam.chat_formats import mistral_system
from mlx_beam.engine.request import TokenEvent
from tests.test_renderer import _started, with_effort, write_tekken

HI = {"role": "user", "content": "hi"}
OWN = {"role": "system", "content": "Be brief."}
PLAIN = "You are a model.\n\nAnswer."
THINK = "Think first.\n[THINK]Your thoughts.[/THINK]Then answer."
TWICE = THINK + "\nAs here: [THINK]It is easy.[/THINK]Yes."


def template_with(default: str) -> str:
    """Writes a chat as v7 and later do; `default`: what one without a system prompt
    gets, as an expression."""
    return f"{{% set default = {default} %}}" + (
        "{{ bos_token }}{% set own = ['system', 'developer'] %}"
        "{% if messages[0]['role'] not in own and default %}"
        "[SYSTEM_PROMPT]{{ default }}[/SYSTEM_PROMPT]{% endif %}"
        "{% for m in messages %}{% if m['role'] in own %}"
        "[SYSTEM_PROMPT]{{ m['content'] }}[/SYSTEM_PROMPT]"
        "{% else %}[INST]{{ m['content'] }}[/INST]{% endif %}{% endfor %}"
    )


def by_template(default: str, *messages) -> str:
    [prompt], _ = chat_template_utils.render_jinja_template(
        conversations=[list(messages)],
        chat_template=template_with(default),
        bos_token="<s>",
    )
    return prompt


def served(folder, monkeypatch, version="v13", template=None, file=None, settings=None):
    write_tekken(folder, version, settings)
    if template is not None:
        (folder / "chat_template.jinja").write_text(template)
    if file is not None:
        (folder / "SYSTEM_PROMPT.txt").write_text(file)
    return _started(folder, monkeypatch)


def prompt_of(started, *messages, **fields) -> str:
    body = {"messages": [*messages], **fields}
    ids = chat.build_prompt(started.tokenizer, chat.parse_chat_request(body, "m"))
    return started.tokenizer.decode(ids)


@pytest.mark.parametrize("text", [PLAIN, THINK, TWICE])
@pytest.mark.parametrize(
    "messages",
    [[HI], [OWN, HI], [{**OWN, "content": ""}, HI], [{**OWN, "role": "developer"}, HI]],
    ids=["none", "own", "empty", "developer"],
)
def test_mistral_common_writes_the_prompt_that_the_template_writes(
    tmp_path, monkeypatch, text, messages
):
    default = repr(text)
    started = served(tmp_path, monkeypatch, template=template_with(default))
    assert prompt_of(started, *messages) == by_template(default, *messages)


TOMORROW = date.today() + timedelta(days=1)


class Tomorrow(datetime):
    """The clock of the day after."""

    @classmethod
    def now(cls, tz=None):
        return datetime.combine(TOMORROW, time(12))


def test_the_date_of_the_template_is_that_of_the_request(tmp_path, monkeypatch):
    template = template_with("'Today is ' ~ strftime_now('%Y-%m-%d')")
    started = served(tmp_path, monkeypatch, template=template)
    assert f"Today is {date.today()}[/SYSTEM_PROMPT]" in prompt_of(started, HI)
    monkeypatch.setattr(chat_template_utils, "datetime", Tomorrow)
    assert f"Today is {TOMORROW}[/SYSTEM_PROMPT]" in prompt_of(started, HI)


def test_the_maker_s_file_speaks_where_no_template_is(tmp_path, monkeypatch):
    folder = tmp_path / "models--maker--Small-3.2" / "snapshots" / ("a" * 40)
    folder.mkdir(parents=True)
    file = 'You are {name}. Today is {today}, {yesterday} is over. Write {"a": 1}.'
    started = served(folder, monkeypatch, file=file)

    def said(today):
        over = f"Today is {today}, {today - timedelta(days=1)} is over"
        return f'[SYSTEM_PROMPT]You are Small-3.2. {over}. Write {{"a": 1}}.[/SYSTEM'

    assert said(date.today()) in prompt_of(started, HI)
    assert started.health()["template"]["default_system_prompt"] == "SYSTEM_PROMPT.txt"
    clock = SimpleNamespace(today=lambda: TOMORROW)
    monkeypatch.setattr(mistral_system, "date", clock)
    assert said(TOMORROW) in prompt_of(started, HI)


def test_the_folder_gives_the_model_its_name_also_from_inside(tmp_path, monkeypatch):
    folder = tmp_path / "My-Model"
    folder.mkdir()
    monkeypatch.chdir(folder)
    started = served(Path("."), monkeypatch, file="You are {name}.")
    assert "[SYSTEM_PROMPT]You are My-Model.[/SYSTEM_PROMPT]" in prompt_of(started, HI)


def test_the_template_goes_before_the_maker_s_file(tmp_path, monkeypatch, caplog):
    """Also where it gives no system prompt: a package takes the text out there."""
    with caplog.at_level("INFO"):
        started = served(
            tmp_path, monkeypatch, template=template_with("''"), file=PLAIN
        )
    assert prompt_of(started, HI) == "<s>[INST]hi[/INST]"
    assert started.health()["template"]["default_system_prompt"] is None
    assert "a chat without a system prompt" not in caplog.text


@pytest.mark.parametrize("where", ["tokenizer_config.json", "chat_template.json"])
@pytest.mark.parametrize("is_list", [False, True])
def test_the_template_is_found_in_each_of_its_places(
    tmp_path, monkeypatch, where, is_list
):
    template = template_with(repr(PLAIN))
    named = [
        {"name": n, "template": t} for n, t in {"x": "", "default": template}.items()
    ]
    (tmp_path / where).write_text(
        json.dumps({"chat_template": named if is_list else template})
    )
    started = served(tmp_path, monkeypatch)
    assert PLAIN in prompt_of(started, HI)


def test_a_model_that_its_system_prompt_makes_think(tmp_path, monkeypatch, caplog):
    with caplog.at_level("INFO"):
        started = served(tmp_path, monkeypatch, template=template_with(repr(THINK)))
    tok = started.tokenizer
    assert tok.has_thinking and can_stop_thinking(tok) and not always_thinks(tok)
    assert "the one of the chat template, and the model thinks by it" in caplog.text
    assert started.health()["template"]["default_system_prompt"] == "chat template"

    def asked(*messages, **fields):
        body = {"messages": [*messages], **fields}
        return chat.to_generation_request(tok, chat.parse_chat_request(body, "m"))

    # As control tokens: in a text they are plain words to mistral-common.
    start, end = (tok.convert_tokens_to_ids(m) for m in ("[THINK]", "[/THINK]"))
    for fields in ({}, {"enable_thinking": True}):
        asks = asked(HI, **fields, max_reasoning_tokens=50)
        assert start in asks.tokens and end in asks.tokens
        assert asks.reasoning.max_tokens == 50 and asks.reasoning.close == (end,)
    for fields in ({"enable_thinking": False}, {"reasoning_effort": "none"}):
        assert tok.decode(asked(HI, **fields).tokens) == "<s>[INST]hi[/INST]"
    assert start not in asked(OWN, HI).tokens
    # A text of a client stays a text.
    assert start not in asked({**OWN, "content": THINK}, HI).tokens

    why, answer = (tok.encode(t, add_special_tokens=False) for t in ("why", "so"))
    asm = TextAssembler(tok, prompt_tokens=asks.tokens, tools=None)
    deltas = [asm.feed(TokenEvent(t, -0.1)) for t in (start, *why, end, *answer)]
    deltas.append(asm.feed(TokenEvent(tok.eos_token_id, -0.1, "stop")))
    assert "".join(d.reasoning or "" for d in deltas) == "why"
    assert "".join(d.content for d in deltas) == "so"


@pytest.mark.parametrize(
    "version, settings, text",
    [
        ("v13", None, PLAIN),
        ("v15", with_effort("none", "none", "high"), PLAIN),
    ],
)
def test_a_system_prompt_that_does_not_make_a_model_think(
    tmp_path, monkeypatch, version, settings, text
):
    template = template_with(repr(text))
    started = served(
        tmp_path, monkeypatch, version, template=template, settings=settings
    )
    tok = started.tokenizer
    assert tok.thinking_switch is None
    assert tok.has_thinking is bool(settings)
    assert f"[SYSTEM_PROMPT]{text}[/SYSTEM_PROMPT]" in prompt_of(started, HI)


NAMELESS = {"chat_template": ["{{ messages }}"]}


@pytest.mark.parametrize(
    "version, file, text, said",
    [
        ("v13", "chat_template.jinja", "{% if %}", "the chat template does not render"),
        (
            "v13",
            "chat_template.jinja",
            "{{ raise_exception('only with a system prompt') }}",
            "only with a system prompt",
        ),
        ("v13", "chat_template.json", "{", "chat_template.json is not JSON"),
        ("v13", "chat_template.json", "[]", "chat_template.json holds no JSON object"),
        ("v13", "chat_template.json", json.dumps(NAMELESS), "chat_template is no"),
        # No think marks in a system prompt: as plain words they would mislead.
        ("v15", "SYSTEM_PROMPT.txt", THINK, "the system prompt of SYSTEM_PROMPT.txt"),
    ],
)
def test_a_system_prompt_that_cannot_be_given_stops_the_start(
    tmp_path, monkeypatch, caplog, version, file, text, said
):
    write_tekken(tmp_path, version, {} if version == "v15" else None)
    (tmp_path / file).write_text(text)
    assert _started(tmp_path, monkeypatch, code=3) is None
    assert said in caplog.text

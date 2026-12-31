"""Who decides whether a model thinks: the request, else the server's template
arguments, else the chat template - the same with an image as without one."""

import pytest

from mlx_beam.api import chat, reasoning
from mlx_beam.api.default_request import check_default_request
from mlx_beam.api.defaults import RequestDefaults
from mlx_beam.api.errors import ApiError
from mlx_beam.api.reasoning import effort_capability
from mlx_beam.api.text import initial_state
from mlx_beam.engine import Engine
from mlx_beam.modalities import Built
from mlx_beam.server import Served
from tests.test_families import MUSE
from tests.test_harmony_without_reasoning import HARMONY
from tests.test_quantized_kv import tiny_llama
from tests.test_request_fields import (
    CHAT,
    MESSAGES,
    OFFERED,
    PARSERS,
    RESPONSES,
    WITH_A_TEMPLATE,
    tokenizer,
)

# The switch is written at the start and at the end, as Gemma 4's template does.
WRITTEN = (
    "{% if on %}high {% endif %}"
    "{% for m in messages %}{% if m.content is string %}{{ m.content }}"
    "{% else %}{% for p in m.content %}{{ p.text or 'none' }} {% endfor %}{% endif %}"
    " {% endfor %}"
    "{% if add_generation_prompt %}<think>{% if not on %} </think>{% endif %}{% endif %}"
)
OFF = "{% set on = enable_thinking | default(false) %}" + WRITTEN
ON = "{% set on = enable_thinking | default(true) %}" + WRITTEN
TEMPLATES = pytest.mark.parametrize("template", [OFF, ON], ids=["off", "on"])
WITH_IMAGE = pytest.mark.parametrize("image", [False, True], ids=["text", "image"])

DATA = "iVBORw0KGgo="
IMAGES = {
    CHAT: {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{DATA}"}},
    MESSAGES: {
        "type": "image",
        "source": {"type": "base64", "media_type": "image/png", "data": DATA},
    },
    RESPONSES: {
        "type": "input_image",
        "image_url": f"data:image/png;base64,{DATA}",
    },
}


class Frontend:
    """Renders as a checkpoint's processor does: past the engine's wrapper."""

    def __init__(self, tok):
        self.tok = tok

    def build(self, messages, images, template_kwargs, max_image_tokens=None):
        ids = bare(self.tok, messages, **template_kwargs)
        head = bare(self.tok, messages, add_generation_prompt=False, **template_kwargs)
        return Built([ids], assistant_start=len(head))

    def positions(self, built):
        return None, 0

    def encode(self, built, proceed=None):
        return []


def bare(tok, messages, add_generation_prompt=True, **variables) -> list[int]:
    return tok._tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=add_generation_prompt,
        tokenize=True,
        return_dict=False,
        **variables,
    )


def turn(url, image: bool) -> dict:
    kind = "input_text" if url == RESPONSES else "text"
    parts = [{"type": kind, "text": "hi"}, *([IMAGES[url]] if image else [])]
    return {"role": "user", "content": parts}


def served(tok, url, image=False, server=None, turns=None, **fields):
    """The parsed request and what the engine gets of it."""
    limit = {CHAT: "max_completion_tokens", RESPONSES: "max_output_tokens"}
    body = {
        "input" if url == RESPONSES else "messages": turns or [turn(url, image)],
        limit.get(url, "max_tokens"): 64,
        **fields,
    }
    defaults = server or RequestDefaults()
    req = PARSERS[url](body, "m", defaults, vision=True)
    req = getattr(req, "chat", req)
    return req, chat.to_generation_request(tok, req, defaults, frontend=Frontend(tok))


def assert_thinks(tok, req, gen, on: bool) -> None:
    """What the server knows of the prompt is what the template wrote."""
    state, _ = initial_state(tok, gen.tokens[req.assistant_start :])
    assert (state == "reasoning") is gen.reasoning.seeded is on


@pytest.mark.parametrize("url", WITH_A_TEMPLATE)
@WITH_IMAGE
@TEMPLATES
def test_without_a_word_in_the_request_the_template_decides(url, image, template):
    tok = tokenizer(template)
    req, gen = served(tok, url, image)
    assert gen.tokens == bare(tok, req.messages)
    assert_thinks(tok, req, gen, template is ON)
    # A limit for every request asks for nothing.
    req, limited = served(tok, url, image, RequestDefaults(max_reasoning_tokens=5))
    assert limited.tokens == gen.tokens and limited.reasoning.max_tokens == 5


ASKS = [
    (CHAT, {"enable_thinking": True}),
    (CHAT, {"reasoning_effort": "low"}),
    (CHAT, {"max_reasoning_tokens": 5}),
    (CHAT, {"thinking_token_budget": 5}),
    (CHAT, {"reasoning": {"max_tokens": 5}}),
    (CHAT, {"chat_template_kwargs": {"reasoning_effort": "low"}}),
    (CHAT, {"chat_template_kwargs": {"thinking_budget": 5}}),
    (RESPONSES, {"reasoning": {"effort": "low"}}),
    (RESPONSES, {"reasoning": {"max_tokens": 5}}),
    (RESPONSES, {"max_reasoning_tokens": 5}),
    (MESSAGES, {"thinking": {"type": "adaptive"}, "output_config": {"effort": "low"}}),
    (MESSAGES, {"thinking": {"type": "enabled", "budget_tokens": 5}}),
    (MESSAGES, {"chat_template_kwargs": {"reasoning_effort": "low"}}),
    (MESSAGES, {"chat_template_kwargs": {"reasoning_strength": "low"}}),
]


@pytest.mark.parametrize("url, fields", ASKS, ids=str)
@WITH_IMAGE
def test_an_effort_word_or_a_budget_switches_thinking_on(url, fields, image):
    tok = tokenizer(OFF)
    # A request goes before the server's arguments.
    for args in ({}, {"enable_thinking": False}, {"thinking": False}):
        server = RequestDefaults(
            chat_template_args=args, compatibility_mode="reasoning"
        )
        req, gen = served(tok, url, image, server, **fields)
        assert gen.tokens == bare(tok, req.messages, enable_thinking=True)
        assert_thinks(tok, req, gen, True)
        assert req.thinking_requested is True


@pytest.mark.parametrize(
    "server, by_server",
    [
        (RequestDefaults(), None),
        (RequestDefaults(chat_template_args={"enable_thinking": True}), True),
        (RequestDefaults(chat_template_args={"reasoning_effort": "high"}), True),
        (RequestDefaults(chat_template_args={"enable_thinking": False}), False),
        (RequestDefaults(chat_template_args={"reasoning_effort": "none"}), False),
        (RequestDefaults(max_reasoning_tokens=0), False),
    ],
    ids=["silent", "on", "high", "off", "none", "zero"],
)
@WITH_IMAGE
@TEMPLATES
def test_the_effort_of_messages_says_how_much_and_not_whether(
    server, by_server, image, template
):
    tok = tokenizer("{{ reasoning_effort or 'none' }} " + template)
    effort = {"output_config": {"effort": "low"}}
    on = template is ON if by_server is None else by_server
    req, gen = served(tok, MESSAGES, image, server, **effort)
    assert_thinks(tok, req, gen, on)
    assert req.thinking_requested is None
    assert tok.decode(gen.tokens).split()[0] == (
        "none" if by_server is False else "low"
    )
    silent = served(tok, MESSAGES, image, server)[1]
    assert silent.reasoning.seeded is gen.reasoning.seeded
    asked = {**effort, "thinking": {"type": "enabled"}}
    req, gen = served(tok, MESSAGES, image, server, **asked)
    assert_thinks(tok, req, gen, True)
    assert tok.decode(gen.tokens).split()[0] == "low"


@pytest.mark.parametrize("word", ["none", "off", "False", False], ids=repr)
def test_the_effort_of_messages_switches_nothing_off(word):
    tok, effort = tokenizer(ON), {"output_config": {"effort": word}}
    for thinking in (None, {"type": "enabled"}, {"type": "adaptive"}):
        with pytest.raises(ApiError, match="thinking: {type: disabled}") as refused:
            served(tok, MESSAGES, thinking=thinking, **effort)
        assert refused.value.status == 400
        assert refused.value.param == "output_config.effort"
    # Without reasoning there is nothing the word could steer.
    req, gen = served(tok, MESSAGES, thinking={"type": "disabled"}, **effort)
    assert_thinks(tok, req, gen, False)
    # The words that do count are named.
    with pytest.raises(ApiError, match="one of minimal, low, medium, high") as refused:
        served(tok, MESSAGES, output_config={"effort": "banana"})
    assert "none" not in str(refused.value)


@pytest.mark.parametrize("url", WITH_A_TEMPLATE)
@TEMPLATES
def test_tools_that_the_template_writes_with_thinking_off_alone_are_not_lost(
    url, template
):
    tools = "{% if not on %}{{ (tools or []) | tojson }} high {% endif %}"
    tok = tokenizer(template + tools)
    offered = {"tools": OFFERED[url]}
    switches = {on: {"chat_template_kwargs": {"enable_thinking": on}} for on in (0, 1)}
    asks = [switches[1], *([{}] if template is ON else [])]
    for fields in asks:
        with pytest.raises(ApiError, match="leaves the tools out|leaves them out"):
            served(tok, url, **offered, **fields)
    _, gen = served(tok, url, **offered, **switches[0])
    assert tok.decode(gen.tokens).endswith("high")


@pytest.mark.parametrize(
    "args",
    [{"reasoning_effort": "low"}, {"reasoning_effort": True}, {"thinking_budget": 5}],
    ids=str,
)
@WITH_IMAGE
def test_a_word_or_a_budget_for_every_request_switches_thinking_on(args, image):
    tok = tokenizer(OFF)
    server = RequestDefaults(chat_template_args=args, compatibility_mode="reasoning")
    req, gen = served(tok, CHAT, image, server)
    assert gen.tokens == bare(tok, req.messages, enable_thinking=True)
    assert_thinks(tok, req, gen, True)
    req, gen = served(tok, CHAT, image, server, enable_thinking=False)
    assert_thinks(tok, req, gen, False)


@pytest.mark.parametrize(
    "url, fields",
    [
        (CHAT, {"max_reasoning_tokens": 0}),
        (CHAT, {"reasoning_effort": "none", "max_reasoning_tokens": 5}),
        (CHAT, {"enable_thinking": False, "max_reasoning_tokens": 5}),
        (RESPONSES, {"reasoning": {"effort": "none", "max_tokens": 5}}),
        (MESSAGES, {"thinking": {"type": "disabled"}}),
        (MESSAGES, {"thinking": {"type": "enabled", "budget_tokens": 0}}),
    ],
    ids=str,
)
@WITH_IMAGE
@TEMPLATES
def test_thinking_switched_off_stays_off(url, fields, image, template):
    tok = tokenizer(template)
    req, gen = served(tok, url, image, **fields)
    assert gen.tokens == bare(tok, req.messages, enable_thinking=False)
    assert_thinks(tok, req, gen, False)


@TEMPLATES
def test_an_image_later_on_leaves_the_prompt_in_front_of_it_as_it_was(template):
    tok = tokenizer(template)
    answered = [turn(CHAT, False), {"role": "assistant", "content": "low"}]
    _, before = served(tok, CHAT, turns=[*answered, turn(CHAT, False)])
    req, after = served(tok, CHAT, turns=[*answered, turn(CHAT, True)])
    kept = len(bare(tok, req.messages[:2], add_generation_prompt=False))
    assert after.tokens != before.tokens
    assert after.tokens[:kept] == before.tokens[:kept]


@WITH_IMAGE
def test_the_switch_goes_under_the_name_the_template_reads(image):
    tok = tokenizer(
        "{% set on = thinking is defined and thinking %}" + WRITTEN,
    )
    nearest = RequestDefaults(compatibility_mode="reasoning")
    for fields, on in (({}, False), ({"reasoning_effort": "low"}, True)):
        req, gen = served(tok, CHAT, image, nearest, **fields)
        assert_thinks(tok, req, gen, on)


EFFORT_FIRST = (
    "{% if reasoning_effort %}{{ reasoning_effort }}"
    "{% elif enable_thinking is false %}low{% else %}high{% endif %} "
    "{{ messages[0].content }} <think>"
)


@pytest.mark.parametrize(
    "args, fields",
    [
        ({}, {"enable_thinking": False}),
        ({}, {"enable_thinking": False, "reasoning_effort": "high"}),
        ({}, {"reasoning_effort": "high", "max_reasoning_tokens": 0}),
        ({"reasoning_effort": "high"}, {"enable_thinking": False}),
        ({"reasoning_effort": "high"}, {"max_reasoning_tokens": 0}),
    ],
    ids=str,
)
def test_off_wins_where_the_template_reads_the_effort_first(args, fields):
    tok = tokenizer(EFFORT_FIRST)
    server = RequestDefaults(chat_template_args=args)
    _, gen = served(tok, CHAT, server=server, **fields)
    assert tok.decode(gen.tokens) == "low hi <think>"
    _, gen = served(tok, CHAT, reasoning_effort="high")
    assert tok.decode(gen.tokens) == "high hi <think>"


def test_a_model_without_a_switch_keeps_the_word_beside_thinking_off():
    tok = tokenizer("{{ reasoning_effort or 'high' }} {{ messages[0].content }}")
    _, gen = served(tok, CHAT, enable_thinking=False, reasoning_effort="low")
    assert tok.decode(gen.tokens) == "low hi"


def test_the_levels_are_read_with_thinking_on():
    checks = (
        "{% if on and reasoning_effort | default('low') not in ['low', 'high'] %}"
        "{{ raise_exception('unknown reasoning_effort') }}{% endif %}"
    )
    tok = tokenizer(OFF + checks)
    assert effort_capability(tok).levels == ("low", "high")


def with_budget(value) -> dict:
    return {"chat_template_kwargs": {"thinking_budget": value}}


@pytest.mark.parametrize("url", WITH_A_TEMPLATE)
@WITH_IMAGE
@TEMPLATES
def test_a_budget_the_template_does_not_read_limits_the_thinking(url, image, template):
    tok, zero = tokenizer(template), RequestDefaults(max_reasoning_tokens=0)
    req, gen = served(tok, url, image, zero, **with_budget(5))
    assert_thinks(tok, req, gen, True)
    assert gen.reasoning.max_tokens == 5
    req, gen = served(tok, url, image, **with_budget(0))
    assert_thinks(tok, req, gen, False)
    assert gen.reasoning.max_tokens == 0


@TEMPLATES
def test_a_template_that_only_names_the_budget_does_not_read_it(template):
    named = "{# thinking_budget #}{% set x = 'thinking_budget' %}"
    tok = tokenizer(named + template)
    for server, fields in (
        (None, with_budget(5)),
        (RequestDefaults(chat_template_args={"thinking_budget": 5}), {}),
    ):
        req, gen = served(tok, CHAT, server=server, **fields)
        assert_thinks(tok, req, gen, True)
        assert gen.reasoning.max_tokens == 5


@pytest.mark.parametrize("value", ["thinking_budget or 512", "thinking_budget | int"])
def test_a_template_that_also_assigns_the_budget_reads_it(value):
    reads = f"{{% set thinking_budget = {value} %}}"
    tok = tokenizer(reads + "{% if thinking_budget == 5 %}low {% endif %}" + ON)
    for budget, start in ((5, "low high hi"), (-1, "high hi")):
        _, gen = served(tok, CHAT, **with_budget(budget))
        assert tok.decode(gen.tokens).startswith(start)
        assert gen.reasoning.max_tokens is None


def test_the_request_s_own_budget_goes_before_one_in_its_template_arguments():
    tok = tokenizer(ON)
    _, gen = served(tok, CHAT, max_reasoning_tokens=9, **with_budget(5))
    assert gen.reasoning.max_tokens == 9
    named = {"thinking": {"type": "enabled", "budget_tokens": 9}}
    _, gen = served(tok, MESSAGES, **named, **with_budget(5))
    assert gen.reasoning.max_tokens == 9


def test_a_template_that_reads_the_budget_gets_it_and_nothing_else_happens():
    # A value that is no budget above 0 asks for nothing: this one is off by itself.
    tok = tokenizer("{% if thinking_budget == 5 %}low {% endif %}" + OFF)
    for value in ("any", 0, -1, 1.5, True):
        req, gen = served(tok, CHAT, **with_budget(value))
        assert_thinks(tok, req, gen, False)
        assert gen.reasoning.max_tokens is None
    req, gen = served(tok, CHAT, **with_budget(5))
    assert_thinks(tok, req, gen, True)
    # As Seed-OSS has it, with a default that the template sets itself.
    unlimited = "{% if thinking_budget is not defined %}{% set thinking_budget = -1 %}"
    tok = tokenizer(
        unlimited + "{% endif %}{% if thinking_budget == 5 %}low {% endif %}" + ON
    )
    for value, start in ((5, "low high hi"), (0, "high hi"), ("any", "high hi")):
        req, gen = served(tok, CHAT, **with_budget(value))
        assert tok.decode(gen.tokens).startswith(start)
        assert_thinks(tok, req, gen, True)
        assert gen.reasoning.max_tokens is None
        server = RequestDefaults(chat_template_args={"thinking_budget": value})
        check_default_request(tok, server)
        assert served(tok, CHAT, server=server)[1].tokens == gen.tokens


@pytest.mark.parametrize("beside", [None, 9], ids=["alone", "beside another"])
@pytest.mark.parametrize("value", ["five", -1, 1.5, True, float("inf")], ids=str)
def test_a_budget_that_is_no_count_is_refused(value, beside):
    tok = tokenizer(ON)
    own = {
        CHAT: {"max_reasoning_tokens": beside},
        RESPONSES: {"reasoning": {"max_tokens": beside}},
        MESSAGES: {"thinking": {"type": "enabled", "budget_tokens": beside}},
    }
    for url in WITH_A_TEMPLATE:
        with pytest.raises(ApiError, match="thinking_budget must be") as refused:
            served(tok, url, **own[url], **with_budget(value))
        assert refused.value.status == 400
        assert refused.value.param == "chat_template_kwargs.thinking_budget"
    server = RequestDefaults(
        chat_template_args={"thinking_budget": value}, max_reasoning_tokens=beside
    )
    with pytest.raises(ValueError, match="thinking_budget must be"):
        check_default_request(tok, server)
    with pytest.raises(ApiError, match="--chat-template-args") as refused:
        served(tok, CHAT, server=server)
    assert refused.value.status == 500


@WITH_IMAGE
@TEMPLATES
def test_a_budget_for_every_request_is_the_server_s_default_budget(image, template):
    tok = tokenizer(template)
    on, off = {"enable_thinking": True}, {"enable_thinking": False}
    five = RequestDefaults(chat_template_args={"thinking_budget": 5})
    zero = RequestDefaults(chat_template_args={"thinking_budget": 0})
    both = RequestDefaults(
        chat_template_args={"thinking_budget": 5}, max_reasoning_tokens=7
    )
    for server, fields, thinks, limit in (
        (five, {}, True, 5),
        (five, on, True, 5),
        (five, {"max_reasoning_tokens": 9}, True, 9),
        (five, off, False, 5),
        (zero, {}, False, 0),
        (zero, on, True, None),
        (both, {}, True, 7),
    ):
        req, gen = served(tok, CHAT, image, server, **fields)
        assert_thinks(tok, req, gen, thinks)
        assert gen.reasoning.max_tokens == limit, (fields, limit)


def test_the_start_refuses_a_budget_below_the_smallest_block_in_the_arguments():
    server = RequestDefaults(chat_template_args={"thinking_budget": 1})
    with pytest.raises(ValueError, match="{'thinking_budget': 1}"):
        check_default_request(HARMONY, server)
    check_default_request(
        HARMONY, RequestDefaults(chat_template_args={"thinking_budget": 100})
    )


def test_no_request_with_a_budget_parses_the_template_again(engine, monkeypatch):
    parsed, parse = [], reasoning._JINJA.parse

    def counted(text, *args):
        parsed.append(text)
        return parse(text, *args)

    monkeypatch.setattr(reasoning._JINJA, "parse", counted)
    # A second run in the same process finds the text of the first.
    reasoning._names_read.cache_clear()
    reasoning._names_assigned.cache_clear()
    tok = tokenizer(ON)
    server = RequestDefaults(chat_template_args={"thinking_budget": 5})
    running = Served(engine, tok, "tiny", defaults=server)
    at_start = len(parsed)
    assert at_start
    for fields in ({}, with_budget(7)):
        assert served(tok, CHAT, server=server, **fields)[1].reasoning.max_tokens
        running.health()
    assert len(parsed) == at_start


THREE_WAYS = (
    "{{ 'none' if enable_thinking is undefined else 'high' if enable_thinking "
    "else 'low' }} {{ messages[0].content }} <think>"
)


@pytest.fixture(scope="module")
def engine():
    engine = Engine(tiny_llama(), max_context=512).start()
    yield engine
    engine.stop()


@pytest.mark.parametrize(
    "flags, by_default",
    [
        ({}, None),
        ({"chat_template_args": {"enable_thinking": True}}, "on"),
        ({"chat_template_args": {"thinking": False}}, "off"),
        ({"chat_template_args": {"reasoning_effort": "low"}}, "on"),
        ({"chat_template_args": {"reasoning_effort": "none"}}, "off"),
        ({"chat_template_args": {"thinking_budget": 5}}, "on"),
        ({"chat_template_args": {"thinking_budget": 0}}, "off"),
        ({"chat_template_args": {"lang": "de"}}, None),
        ({"max_reasoning_tokens": 0}, "off"),
        ({"max_reasoning_tokens": 5}, None),
    ],
    ids=str,
)
def test_health_says_whether_a_silent_request_thinks_and_who_decided(
    engine, flags, by_default
):
    flags = {**flags, "compatibility_mode": "reasoning"}
    server = RequestDefaults.resolve(flags=flags)

    def told_of(tok) -> dict:
        served = Served(engine, tok, "tiny", defaults=server)
        return served.health()["reasoning"].get("default")

    for template, own in ((OFF, "off"), (ON, "on")):
        tok = tokenizer(template)
        told = told_of(tok)
        source = "flag" if by_default else "chat template"
        assert told == {"value": by_default or own, "source": source}
        req, gen = served(tok, CHAT, server=server)
        assert_thinks(tok, req, gen, told["value"] == "on")
    # Neither on nor off without a word.
    assert told_of(tokenizer(THREE_WAYS))["value"] == by_default


SILENT = {"value": None, "source": "chat template"}


@pytest.mark.parametrize("name", ["harmony", "muse", "opened"])
@pytest.mark.parametrize(
    "flags, is_off",
    [
        ({}, False),
        ({"chat_template_args": {"enable_thinking": True}}, False),
        ({"max_reasoning_tokens": 100}, False),
        ({"chat_template_args": {"enable_thinking": False}}, True),
        ({"chat_template_args": {"thinking": False}}, True),
        ({"chat_template_args": {"reasoning_effort": "none"}}, True),
        ({"chat_template_args": {"thinking_budget": 0}}, True),
        ({"max_reasoning_tokens": 0}, True),
    ],
    ids=str,
)
def test_health_says_where_a_flag_has_every_silent_request_refused(
    engine, name, flags, is_off
):
    """A model without a switch cannot do what the flag says. Where its prompt
    has opened the block, a budget of 0 closes it at once instead."""
    opened = tokenizer("{{ messages[0].content }} <think>")
    tok = {"harmony": HARMONY, "muse": MUSE, "opened": opened}[name]
    server = RequestDefaults.resolve(flags=flags)
    check_default_request(tok, server)
    told = Served(engine, tok, "tiny", defaults=server).health()["reasoning"]
    body = {"messages": [{"role": "user", "content": "hi"}]}
    try:
        req = chat.parse_chat_request(body, "m", server)
        limit = chat.to_generation_request(tok, req, server).reasoning.max_tokens
    except ApiError as e:
        assert e.status == 400 and "the server's default" in str(e)
        got = "refused"
    else:
        got = "off" if limit == 0 else None
    assert (got is not None) is is_off
    told = told.get("default")
    assert told == ({"value": got, "source": "flag"} if is_off else SILENT)


def test_health_names_the_budget_that_holds(engine):
    flags = {"chat_template_args": {"thinking_budget": 5}}
    served = Served(
        engine, tokenizer(OFF), "tiny", defaults=RequestDefaults.resolve(flags=flags)
    )
    health = served.health()
    assert health["reasoning"].get("default") == {"value": "on", "source": "flag"}
    told = health["api"]["defaults"]["max_reasoning_tokens"]
    assert told == {"value": 5, "source": "flag"}

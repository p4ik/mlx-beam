"""A wish that the model cannot fulfil: a 400 that says what to do, or what comes
nearest, named in the header, the log and /health."""

import json
import threading
import urllib.request

import pytest

from mlx_beam._vendor.mlx_lm.tokenizer_utils import TokenizerWrapper
from mlx_beam.api import chat, compatibility, messages, responses
from mlx_beam.api.default_request import (
    check_default_request,
    check_default_thinking,
)
from mlx_beam.api.defaults import RequestDefaults
from mlx_beam.api.errors import ApiError
from mlx_beam.engine import Engine
from mlx_beam.server import BeamServer, Served
from tests.stub_tokenizer import StubTokenizer
from tests.test_api import word_tokenizer
from tests.test_families import HARMONY, MUSE
from tests.test_quantized_kv import tiny_llama
from tests.test_reasoning import LevelTokenizer
from tests.test_thinking import Seeding

USER = [{"role": "user", "content": "w1"}]
# How a request names a level on each surface, and the field that a refusal names.
LEVELS = {
    "chat": (lambda word: {"reasoning_effort": word}, "reasoning_effort"),
    "responses": (lambda word: {"reasoning": {"effort": word}}, "reasoning.effort"),
    "messages": (
        lambda word: {"output_config": {"effort": word}},
        "output_config.effort",
    ),
    "arguments": (
        lambda word: {"chat_template_kwargs": {"reasoning_effort": word}},
        "chat_template_kwargs.reasoning_effort",
    ),
}
# How it switches thinking off, by the surface and the field.
OFF = {
    ("chat", "enable_thinking"): {"enable_thinking": False},
    ("chat", "reasoning_effort"): {"reasoning_effort": "none"},
    ("chat", "thinking"): {"thinking": {"type": "disabled"}},
    ("chat", "max_reasoning_tokens"): {"max_reasoning_tokens": 0},
    ("chat", "chat_template_kwargs.enable_thinking"): {
        "chat_template_kwargs": {"enable_thinking": False}
    },
    ("responses", "max_reasoning_tokens"): {
        "chat_template_kwargs": {"thinking_budget": 0}
    },
    ("messages", "thinking"): {"thinking": {"type": "disabled"}},
    ("responses", "reasoning.effort"): {"reasoning": {"effort": "none"}},
}


class PlainTokenizer(StubTokenizer):
    """One of a model that does not think."""

    chat_template = "{{ messages }}"
    has_thinking = False
    thinking_switch = None


class SwitchTokenizer(LevelTokenizer):
    """A template that only switches thinking on and off."""

    chat_template = "{{ enable_thinking }}"
    has_thinking = True
    thinking_switch = "template"


def built(tok, surface, mode, fields, **server):
    """The request as the server builds its prompt."""
    defaults = RequestDefaults(compatibility_mode=mode, **server)
    return generated(tok, surface, defaults, fields)[0]


def generated(tok, surface, defaults, fields):
    """The request, and what the engine gets."""
    if surface == "responses":
        body = {"input": "w1", **fields}
        req = responses.parse_responses_request(body, "m", defaults).chat
    elif surface == "messages":
        body = {"messages": USER, "max_tokens": 8, **fields}
        req = messages.parse_messages_request(body, "m", defaults).chat
    else:
        req = chat.parse_chat_request({"messages": USER, **fields}, "m", defaults)
    return req, chat.to_generation_request(tok, req, defaults)


@pytest.mark.parametrize("surface", LEVELS)
def test_a_level_that_the_model_lacks_is_refused_or_replaced(surface):
    asks, name = LEVELS[surface]
    with pytest.raises(ApiError) as refused:
        built(LevelTokenizer(), surface, "off", asks("low"))
    assert (refused.value.status, refused.value.param) == (400, name)
    said = str(refused.value)
    assert said.startswith(f"{name}: low is no level of this model")
    assert "medium, xhigh" in said and "--compatibility-mode reasoning" in said
    tok = LevelTokenizer()
    req = built(tok, surface, "reasoning", asks("low"))
    assert req.adjusted == {name: "medium"} and tok.seen[-1] == "medium"


@pytest.mark.parametrize("mode", compatibility.MODES)
@pytest.mark.parametrize("surface", LEVELS)
def test_a_level_that_the_model_has_is_taken_as_it_is(surface, mode):
    asks, _ = LEVELS[surface]
    tok = LevelTokenizer()
    assert built(tok, surface, mode, asks("xhigh")).adjusted == {}
    assert tok.seen[-1] == "xhigh"


@pytest.mark.parametrize("mode", compatibility.MODES)
def test_a_word_under_its_other_name_is_no_other_level(mode):
    class Ultra(LevelTokenizer):
        accepted = ("low", "ultra")

    for word in ("max", "ultra"):
        req = built(Ultra(), "chat", mode, {"reasoning_effort": word})
        assert req.adjusted == {}


@pytest.mark.parametrize("mode", compatibility.MODES)
def test_a_level_beside_thinking_that_is_off_asks_for_nothing(mode):
    fields = {"output_config": {"effort": "low"}, "thinking": {"type": "disabled"}}
    assert built(SwitchTokenizer(), "messages", mode, fields).adjusted == {}


@pytest.mark.parametrize("surface", LEVELS)
def test_a_model_without_levels_only_thinks(surface):
    asks, name = LEVELS[surface]
    with pytest.raises(ApiError, match="it thinks or it does not") as refused:
        built(SwitchTokenizer(), surface, "off", asks("low"))
    assert refused.value.param == name
    assert "--compatibility-mode reasoning" in str(refused.value)
    req = built(SwitchTokenizer(), surface, "reasoning", asks("low"))
    assert req.adjusted == {name: "ignored" if surface == "messages" else "on"}


@pytest.mark.parametrize("model, lowest", [(HARMONY, "low"), (MUSE, "low")])
@pytest.mark.parametrize("surface, name", OFF)
def test_a_model_that_always_thinks_does_so_as_little_as_it_can(
    model, lowest, surface, name
):
    fields = OFF[surface, name]
    with pytest.raises(ApiError) as refused:
        built(model, surface, "off", fields)
    assert refused.value.status == 400
    assert "--compatibility-mode reasoning" in str(refused.value)
    req = built(model, surface, "reasoning", fields)
    assert req.adjusted == {name: lowest}
    asked = {"messages": USER, "reasoning_effort": lowest}
    twin = chat.parse_chat_request(asked, "m")
    assert chat.build_prompt(model, req) == chat.build_prompt(model, twin)


# How it switches thinking on, by the surface and the field.
ON = {
    ("chat", "enable_thinking"): {"enable_thinking": True},
    ("chat", "thinking"): {"thinking": {"type": "enabled"}},
    ("chat", "chat_template_kwargs.thinking"): {
        "chat_template_kwargs": {"thinking": True}
    },
    ("messages", "thinking"): {"thinking": {"type": "adaptive"}},
}


@pytest.mark.parametrize("surface, name", ON)
def test_a_model_that_does_not_think_answers_without_it(surface, name):
    fields = ON[surface, name]
    with pytest.raises(ApiError, match="this model does not think") as refused:
        built(PlainTokenizer(), surface, "off", fields)
    assert (refused.value.status, refused.value.param) == (400, name)
    assert "--compatibility-mode reasoning" in str(refused.value)
    req = built(PlainTokenizer(), surface, "reasoning", fields)
    assert req.adjusted == {name: "off"}


@pytest.mark.parametrize("surface", LEVELS)
def test_a_level_for_a_model_that_does_not_think(surface):
    asks, name = LEVELS[surface]
    with pytest.raises(ApiError, match="this model does not think") as refused:
        built(PlainTokenizer(), surface, "off", asks("low"))
    assert refused.value.param == name
    req = built(PlainTokenizer(), surface, "reasoning", asks("low"))
    assert req.adjusted == {name: "off"}


@pytest.mark.parametrize("mode", compatibility.MODES)
@pytest.mark.parametrize(
    "fields",
    [{"max_reasoning_tokens": 5}, {"enable_thinking": False}, {}],
    ids=["budget", "off", "silent"],
)
def test_a_model_that_does_not_think_keeps_a_limit_and_off(fields, mode):
    assert built(PlainTokenizer(), "chat", mode, fields).adjusted == {}


@pytest.mark.parametrize(
    "tok, args, used",
    [
        (HARMONY, {"enable_thinking": False}, "low"),
        (HARMONY, {"reasoning_effort": "none"}, "low"),
        (LevelTokenizer(), {"reasoning_effort": "low"}, "medium"),
        (PlainTokenizer(), {"reasoning_effort": "low"}, "off"),
    ],
)
def test_a_default_of_the_server_is_adjusted_as_a_request_is(tok, args, used):
    server = {"chat_template_args": args}
    req = built(tok, "chat", "reasoning", {}, **server)
    assert req.adjusted == {"--chat-template-args": used}


@pytest.mark.parametrize("mode", compatibility.MODES)
@pytest.mark.parametrize("surface", ["chat", "responses", "arguments"])
def test_true_asks_for_thinking_and_for_no_level(surface, mode):
    asks, name = LEVELS[surface]
    server = {"chat_template_args": {"reasoning_effort": True}}
    for tok in (LevelTokenizer(), SwitchTokenizer()):
        assert built(tok, surface, mode, asks(True)).adjusted == {}
        assert built(tok, surface, mode, {}, **server).adjusted == {}
        check_default_thinking(tok, RequestDefaults(**server))
    with pytest.raises(ApiError, match="this model does not think"):
        built(PlainTokenizer(), surface, "off", asks(True))
    req = built(PlainTokenizer(), surface, "reasoning", asks(True))
    assert req.adjusted == {name: "off"}


@pytest.mark.parametrize("mode", compatibility.MODES)
def test_an_answer_that_goes_on_does_not_think_whatever_is_asked(mode):
    turns = [*USER, {"role": "assistant", "content": "w2"}]
    going_on = {"messages": turns, "continue_final_message": True}
    for fields in ({"enable_thinking": True}, {"reasoning_effort": "low"}):
        for tok in (PlainTokenizer(), SwitchTokenizer()):
            assert built(tok, "chat", mode, {**going_on, **fields}).adjusted == {}
    assert built(LevelTokenizer(), "chat", mode, going_on).adjusted == {}


def test_the_level_in_the_prompt_of_an_answer_that_goes_on_is_compared():
    """A template writes it there all the same."""
    turns = [*USER, {"role": "assistant", "content": "w2"}]
    fields = {"messages": turns, "continue_final_message": True}
    fields["reasoning_effort"] = "low"
    with pytest.raises(ApiError, match="low is no level of this model"):
        built(LevelTokenizer(), "chat", "off", fields)
    req = built(LevelTokenizer(), "chat", "reasoning", fields)
    assert req.adjusted == {"reasoning_effort": "medium"}


def test_a_renderer_that_nothing_is_known_of_judges_a_word_itself():
    class Unseen(StubTokenizer):
        chat_template = None

        def apply_chat_template(self, messages, reasoning_effort=None, **kw):
            if reasoning_effort not in (None, "medium"):
                raise ValueError(f"reasoning effort {reasoning_effort} is not known")
            return super().apply_chat_template(messages, **kw)

    asks, name = LEVELS["arguments"]
    medium = {"reasoning_effort": "medium"}
    check_default_thinking(Unseen(), RequestDefaults(chat_template_args=medium))
    for mode in compatibility.MODES:
        assert built(Unseen(), "chat", mode, asks("medium")).adjusted == {}
    with pytest.raises(
        ApiError, match="^chat_template_kwargs.reasoning_effort: the chat .* low"
    ):
        built(Unseen(), "chat", "off", asks("low"))
    req = built(Unseen(), "chat", "reasoning", asks("low"))
    assert req.adjusted == {name: "medium"}
    with pytest.raises(ValueError, match="the chat template refuses low"):
        low = {"reasoning_effort": "low"}
        check_default_thinking(Unseen(), RequestDefaults(chat_template_args=low))
    # A field of the request reaches it too.
    req = built(Unseen(), "chat", "off", medium)
    assert req.template_kwargs["reasoning_effort"] == "medium"


class OnlyHigh(StubTokenizer):
    """A renderer without a text that takes one level, as mistral-common does."""

    chat_template = None
    has_thinking = False
    thinking_switch = None

    def apply_chat_template(self, messages, reasoning_effort=None, **kw):
        self.took = reasoning_effort
        if reasoning_effort not in (None, "high"):
            raise ValueError(f"reasoning effort {reasoning_effort} is not known")
        return super().apply_chat_template(messages, **kw)


@pytest.mark.parametrize("mode", compatibility.MODES)
@pytest.mark.parametrize("surface", ["chat", "arguments"])
def test_true_takes_the_level_that_such_a_renderer_has(surface, mode):
    asks, _ = LEVELS[surface]
    tok = OnlyHigh()
    assert built(tok, surface, mode, asks(True)).adjusted == {} and tok.took == "high"
    server = {"chat_template_args": {"reasoning_effort": True}}
    assert built(tok, surface, mode, {}, **server).adjusted == {} and tok.took == "high"
    check_default_request(tok, RequestDefaults(**server, compatibility_mode=mode))


@pytest.mark.parametrize("word", ["minimal", "low", "medium", "xhigh", "max"])
def test_the_nearest_level_of_such_a_renderer_is_found_from_each(word):
    req = built(OnlyHigh(), "chat", "reasoning", {"reasoning_effort": word})
    assert req.adjusted == {"reasoning_effort": "high"}


@pytest.mark.parametrize("mode", compatibility.MODES)
@pytest.mark.parametrize("tok", [SwitchTokenizer(), PlainTokenizer(), HARMONY])
def test_another_variable_of_a_template_is_no_level(tok, mode):
    for own in ({"reasoning_format": "parsed"}, {"reasoning_split": True}):
        req = built(tok, "chat", mode, {"chat_template_kwargs": own})
        assert req.adjusted == {}


@pytest.mark.parametrize("mode", compatibility.MODES)
@pytest.mark.parametrize("value", [["x"], 5, "none"], ids=str)
def test_what_a_client_sends_as_a_level_never_goes_out(value, mode):
    class Strength(StubTokenizer):
        chat_template = "{{ reasoning_strength }}"

    fields = {
        "reasoning_effort": "high",
        "chat_template_kwargs": {"reasoning_strength": value},
    }
    req = built(Strength(), "chat", mode, fields)
    assert req.adjusted == {} and req.template_kwargs["reasoning_strength"] == value


def test_the_lowest_level_that_a_prompt_takes_is_the_one_in_the_header():
    class Picky(LevelTokenizer):
        """Always thinks, and takes its lowest level only without tools."""

        thinking_switch = None

        def apply_chat_template(self, messages, reasoning_effort=None, **kw):
            if kw.get("tools") and reasoning_effort == "medium":
                raise ValueError("Unexpected reasoning effort: medium")
            return super().apply_chat_template(messages, reasoning_effort, **kw)

    tools = [{"type": "function", "function": {"name": "f", "parameters": {}}}]
    req = built(Picky(), "chat", "reasoning", {"enable_thinking": False})
    assert req.adjusted == {"enable_thinking": "medium"}
    fields = {"enable_thinking": False, "tools": tools}
    req = built(Picky(), "chat", "reasoning", fields)
    assert req.adjusted == {"enable_thinking": "xhigh"}
    with pytest.raises(ApiError, match="ask for less with reasoning_effort: medium"):
        built(Picky(), "chat", "off", {"enable_thinking": False})


@pytest.mark.parametrize("mode", compatibility.MODES)
def test_thinking_off_leaves_no_level_for_a_renderer_without_a_text(mode):
    fields = {"enable_thinking": False, "reasoning_effort": "low"}
    tok = OnlyHigh()
    assert built(tok, "chat", mode, fields).adjusted == {} and tok.took is None


@pytest.mark.parametrize("mode", compatibility.MODES)
def test_the_switch_of_a_default_template_beside_one_for_tools_is_known(mode):
    text = "{{ messages[0].content }}{% if enable_thinking %} <think>{% endif %}"
    inner = word_tokenizer(("<think>", "</think>"), text)._tokenizer
    inner.chat_template = {"default": text, "tool_use": text}
    tok = TokenizerWrapper(inner)
    assert tok.has_thinking and tok.thinking_switch == "template"
    req, generation = generated(
        tok,
        "chat",
        RequestDefaults(compatibility_mode=mode),
        {"messages": [{"role": "user", "content": "hi"}], "enable_thinking": True},
    )
    assert req.adjusted == {}
    assert tok.decode(generation.tokens).endswith("<think>")


def test_a_template_for_tools_beside_the_default_says_what_it_reads():
    class Named(LevelTokenizer):
        chat_template = {"default": "{{ reasoning_strength }}", "tool_use": "{{ a }}"}

        def apply_chat_template(self, messages, reasoning_strength=None, **kw):
            return super().apply_chat_template(messages, reasoning_strength, **kw)

    tok = Named()
    req = built(tok, "chat", "reasoning", {"reasoning_effort": "low"})
    assert req.adjusted == {"reasoning_effort": "medium"} and tok.seen[-1] == "medium"


class Opens(Seeding):
    """Its template opens the block itself, and has no switch and no levels."""

    thinking_switch = None

    def apply_chat_template(self, messages, enable_thinking=None, **kw):
        return super().apply_chat_template(messages, **kw)


class Writes(StubTokenizer):
    """The model writes the marks of its block itself, and has no switch."""

    thinking_switch = None


@pytest.mark.parametrize(
    "server",
    [{}, {"max_reasoning_tokens": 0}, {"chat_template_args": {"thinking": False}}],
    ids=["silent", "zero", "off"],
)
@pytest.mark.parametrize("fields", [{}, {"max_reasoning_tokens": 0}], ids=["", "zero"])
@pytest.mark.parametrize("surface, name", OFF)
def test_a_block_that_the_prompt_opens_ends_at_once(surface, name, fields, server):
    """Thinking off is what the answer has then, so nothing was adjusted."""
    fields = {**OFF[surface, name], **(fields if surface == "chat" else {})}
    defaults = RequestDefaults(compatibility_mode="reasoning", **server)
    req, generation = generated(Opens(), surface, defaults, fields)
    assert req.adjusted == {}
    assert generation.reasoning.seeded and generation.reasoning.max_tokens == 0


def test_a_budget_of_zero_beside_thinking_off_is_kept_where_it_can_be():
    zero = {"max_reasoning_tokens": 0}
    off = {"enable_thinking": False}
    for server, fields in (({}, {**off, **zero}), (zero, off)):
        defaults = RequestDefaults(compatibility_mode="reasoning", **server)
        req, generation = generated(Writes(), "chat", defaults, fields)
        assert req.adjusted == {} and generation.reasoning.max_tokens == 0
    # Kept from its block without being told to, it would think in the answer.
    defaults = RequestDefaults(compatibility_mode="reasoning")
    req, generation = generated(Writes(), "chat", defaults, off)
    assert req.adjusted == {"enable_thinking": "on"}
    assert generation.reasoning.max_tokens is None


@pytest.mark.parametrize(
    "server",
    [{"max_reasoning_tokens": 40}, {"chat_template_args": {"thinking_budget": 40}}],
    ids=["flag", "argument"],
)
@pytest.mark.parametrize("fields", [{}, {"enable_thinking": False}], ids=["", "off"])
@pytest.mark.parametrize("model", [HARMONY, MUSE], ids=["harmony", "muse"])
def test_a_budget_of_zero_that_is_lifted_leaves_the_one_of_the_server(
    model, fields, server
):
    defaults = RequestDefaults(compatibility_mode="reasoning", **server)
    fields = {**fields, "max_reasoning_tokens": 0}
    req, generation = generated(model, "chat", defaults, fields)
    assert generation.reasoning.max_tokens == 40
    assert req.adjusted == dict.fromkeys(fields, "low")


def test_the_switch_that_counts_is_the_one_in_the_header():
    """That among the arguments goes before the field."""
    name = "chat_template_kwargs.enable_thinking"
    for tok, asked, used in ((HARMONY, False, "low"), (PlainTokenizer(), True, "off")):
        own = {"chat_template_kwargs": {"enable_thinking": asked}}
        fields = {"enable_thinking": not asked, **own}
        assert built(tok, "chat", "reasoning", fields).adjusted == {name: used}
    with pytest.raises(ApiError, match=f"^{name}: this model does not think"):
        built(tok, "chat", "off", fields)


def test_both_wishes_for_thinking_off_are_in_the_header():
    fields = {"enable_thinking": False, "max_reasoning_tokens": 0}
    req = built(HARMONY, "chat", "reasoning", fields)
    assert req.adjusted == {"enable_thinking": "low", "max_reasoning_tokens": "low"}
    req = built(HARMONY, "chat", "reasoning", {}, max_reasoning_tokens=0)
    assert req.adjusted == {"--max-reasoning-tokens": "low"}


def test_such_a_default_is_off_in_health():
    defaults = RequestDefaults(
        chat_template_args={"enable_thinking": False}, compatibility_mode="reasoning"
    )
    told = chat.thinking_default(Opens(), defaults)
    assert told == {"value": "off", "source": "compatibility mode"}
    req, generation = generated(Opens(), "chat", defaults, {})
    assert req.adjusted == {} and generation.reasoning.max_tokens == 0


def test_a_block_that_ends_at_once_leaves_no_level_in_the_header():
    fields = {"reasoning_effort": "medium", "max_reasoning_tokens": 0}
    assert built(Opens(), "chat", "reasoning", fields).adjusted == {}


@pytest.mark.parametrize("mode", compatibility.MODES)
def test_a_model_that_takes_a_level_thinks_though_its_marks_are_unknown(mode):
    class Unmarked(LevelTokenizer):
        has_thinking = False
        thinking_switch = None

    class Unseen(Unmarked):
        chat_template = None

    fields = {"thinking": {"type": "adaptive"}, "output_config": {"effort": "xhigh"}}
    for tok in (Unmarked(), Unseen()):
        req = built(tok, "messages", mode, fields)
        assert req.adjusted == {} and tok.seen[-1] == "xhigh"
    assert built(Unmarked(), "chat", mode, {"enable_thinking": True}).adjusted == {}


def test_a_switch_for_a_model_of_which_nothing_is_known():
    class Unseen(StubTokenizer):
        chat_template = None
        has_thinking = False
        thinking_switch = None

    fields = {"enable_thinking": True}
    with pytest.raises(ApiError, match="^enable_thinking: nothing says .*reasoning_ef"):
        built(Unseen(), "chat", "off", fields)
    req = built(Unseen(), "chat", "reasoning", fields)
    assert req.adjusted == {"enable_thinking": "ignored"}


def test_a_level_under_the_template_s_own_name_is_compared_too():
    class Strength(LevelTokenizer):
        chat_template = "{{ reasoning_strength }}"

        def apply_chat_template(self, messages, reasoning_strength=None, **kw):
            if reasoning_strength not in (None, *self.accepted):
                raise ValueError(f"unsupported reasoning_strength {reasoning_strength}")
            self.seen.append(reasoning_strength)
            return StubTokenizer.apply_chat_template(self, messages, **kw)

    fields = {"chat_template_kwargs": {"reasoning_strength": "low"}}
    name = "chat_template_kwargs.reasoning_strength"
    with pytest.raises(ApiError, match=f"^{name}: the chat template refuses low"):
        built(Strength(), "chat", "off", fields)
    assert built(Strength(), "chat", "reasoning", fields).adjusted == {name: "medium"}
    server = {"chat_template_args": {"reasoning_strength": "low"}}
    with pytest.raises(ValueError, match="^--chat-template-args: .* refuses low"):
        check_default_thinking(Strength(), RequestDefaults(**server))
    req = built(Strength(), "chat", "reasoning", {}, **server)
    assert req.adjusted == {"--chat-template-args": "medium"}


def test_one_level_under_another_name_goes_before_the_nearest():
    class Moderate(LevelTokenizer):
        accepted = ("low", "moderate", "high")

    medium = {"reasoning_effort": "medium"}
    for mode in compatibility.MODES:
        tok = Moderate()
        assert built(tok, "chat", mode, medium).adjusted == {}
        assert tok.seen[-1] == "moderate"
    check_default_thinking(Moderate(), RequestDefaults(chat_template_args=medium))


def test_a_request_goes_before_a_default_that_would_be_adjusted():
    server = {"chat_template_args": {"reasoning_effort": "low"}}
    for fields in ({"reasoning_effort": "xhigh"}, {"enable_thinking": False}):
        req = built(LevelTokenizer(), "chat", "reasoning", fields, **server)
        assert req.adjusted == {}


def test_a_refused_default_of_the_server_names_the_mode_too():
    off = {"chat_template_args": {"enable_thinking": False}}
    with pytest.raises(ApiError, match="--compatibility-mode reasoning"):
        built(HARMONY, "chat", "off", {}, **off)


OFF_BY_DEFAULT = [
    ({"chat_template_args": {"enable_thinking": False}}, "--chat-template-args"),
    ({"chat_template_args": {"reasoning_effort": "none"}}, "--chat-template-args"),
    ({"max_reasoning_tokens": 0}, "--max-reasoning-tokens"),
]


@pytest.mark.parametrize("server, name", OFF_BY_DEFAULT)
@pytest.mark.parametrize("model", [HARMONY, MUSE], ids=["harmony", "muse"])
def test_a_default_that_switches_off_a_model_that_always_thinks(model, server, name):
    with pytest.raises(
        ValueError, match=f"^{name}: .* cannot switch its reasoning off"
    ):
        check_default_thinking(model, RequestDefaults(**server))
    defaults = RequestDefaults(**server, compatibility_mode="reasoning")
    check_default_thinking(model, defaults)
    told = chat.thinking_default(model, defaults)
    assert told == {"value": "on", "source": "compatibility mode"}
    req = built(model, "chat", "reasoning", {}, **server)
    assert req.adjusted == {name: "low"}
    twin = chat.parse_chat_request({"messages": USER, "reasoning_effort": "low"}, "m")
    assert chat.build_prompt(model, req) == chat.build_prompt(model, twin)


KNOWN = [
    (LevelTokenizer(), {}),
    (LevelTokenizer(), {"reasoning_effort": "xhigh"}),
    (LevelTokenizer(), {"reasoning_effort": "XHIGH"}),
    (LevelTokenizer(), {"reasoning_effort": "none"}),
    (PlainTokenizer(), {"enable_thinking": False}),
    (SwitchTokenizer(), {"enable_thinking": True}),
    # Of these the start says that they have no effect here.
    (PlainTokenizer(), {"enable_thinking": True}),
    (PlainTokenizer(), {"reasoning_effort": True}),
]
UNKNOWN = [
    (LevelTokenizer(), {"reasoning_effort": "low"}, "send one of medium, xhigh"),
    (SwitchTokenizer(), {"reasoning_effort": "low"}, "it thinks or it does not"),
    (PlainTokenizer(), {"reasoning_effort": "low"}, "does not think"),
    (PlainTokenizer(), {"reasoning_strength": "low"}, "does not think"),
    (SwitchTokenizer(), {"reasoning_strength": "low"}, "it thinks or it does not"),
    # Requests that switch thinking on would be refused.
    (
        LevelTokenizer(),
        {"enable_thinking": False, "reasoning_effort": "low"},
        "send one of medium, xhigh",
    ),
]


def test_the_start_refuses_a_default_that_the_model_cannot_follow():
    for tok, args in KNOWN:
        check_default_thinking(tok, RequestDefaults(chat_template_args=args))
        assert built(tok, "chat", "off", {}, chat_template_args=args).adjusted == {}
    for tok, args, why in UNKNOWN:
        with pytest.raises(ValueError, match=f"^--chat-template-args: .*{why}"):
            check_default_thinking(tok, RequestDefaults(chat_template_args=args))
        asked = {} if args.get("enable_thinking", True) else {"enable_thinking": True}
        req = built(tok, "chat", "reasoning", asked, chat_template_args=args)
        assert list(req.adjusted) == ["--chat-template-args"]


def test_a_level_that_only_the_template_knows_is_a_default_too():
    class Brief(LevelTokenizer):
        accepted = ("low", "brief")

    args = {"reasoning_effort": "brief"}
    check_default_thinking(Brief(), RequestDefaults(chat_template_args=args))
    for mode in compatibility.MODES:
        assert built(Brief(), "chat", mode, args).adjusted == {}


def test_a_budget_of_zero_that_the_prompt_can_keep_is_kept():
    assert (
        built(Opens(), "chat", "reasoning", {"max_reasoning_tokens": 0}).adjusted == {}
    )


@pytest.mark.parametrize("mode", compatibility.MODES)
def test_a_level_under_the_template_s_own_name_is_what_the_request_asks_for(mode):
    """What a client sends there reaches the template, and never a header."""
    sent = "low\r\nset-cookie: a=b"
    fields = {
        "reasoning_effort": "low",
        "chat_template_kwargs": {"reasoning_strength": sent},
    }
    req = built(MUSE, "chat", mode, fields)
    assert req.adjusted == {} and req.template_kwargs["reasoning_strength"] == sent


def test_the_lowest_level_goes_before_one_beside_thinking_off():
    fields = {
        "enable_thinking": False,
        "chat_template_kwargs": {"reasoning_strength": "high"},
    }
    req = built(MUSE, "chat", "reasoning", fields)
    assert req.adjusted == {"enable_thinking": "low"}
    assert req.template_kwargs["reasoning_strength"] == "low"


def test_the_level_of_messages_switches_nothing_on_here_either():
    asks, name = LEVELS["messages"]
    req = built(SwitchTokenizer(), "messages", "reasoning", asks("low"))
    assert req.adjusted == {name: "ignored"}
    assert "enable_thinking" not in req.template_kwargs
    fields = {**asks("low"), "thinking": {"type": "adaptive"}}
    req = built(SwitchTokenizer(), "messages", "reasoning", fields)
    assert req.adjusted == {name: "on"} and req.template_kwargs["enable_thinking"]


def test_a_second_render_without_thinking_leaves_no_level_behind():
    fields = {"reasoning_effort": "low", "max_reasoning_tokens": 0}
    req = built(LevelTokenizer(), "chat", "reasoning", fields)
    assert req.template_kwargs["enable_thinking"] is False and req.adjusted == {}


@pytest.fixture
def server():
    engine = Engine(tiny_llama()).start()
    defaults = RequestDefaults(compatibility_mode="reasoning")
    served = Served(engine, LevelTokenizer(), "tiny", defaults=defaults)
    httpd = BeamServer(served, port=0)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield httpd
    httpd.shutdown()
    engine.stop()


def post(server, path, body):
    """(headers, body) of the answer."""
    url = f"http://127.0.0.1:{server.server_port}{path}"
    data = json.dumps(body).encode()
    asked = urllib.request.Request(url, data, {"Content-Type": "application/json"})
    with urllib.request.urlopen(asked, timeout=20) as answer:
        return answer.headers, answer.read()


BODIES = {
    "/v1/chat/completions": (
        {"messages": USER, "max_tokens": 1, "reasoning_effort": "low"},
        "reasoning_effort",
    ),
    "/v1/messages": (
        {"messages": USER, "max_tokens": 1, "output_config": {"effort": "low"}},
        "output_config.effort",
    ),
    "/v1/responses": (
        {"input": "w1", "max_output_tokens": 1, "reasoning": {"effort": "low"}},
        "reasoning.effort",
    ),
}


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("path", BODIES)
def test_what_was_adjusted_is_in_the_header_the_log_and_health(
    server, path, stream, caplog
):
    body, name = BODIES[path]
    with caplog.at_level("WARNING"):
        for _ in range(2):
            headers, _ = post(server, path, {**body, "stream": stream})
            assert headers[compatibility.HEADER] == f"{name}=medium"
    [line] = [m for m in caplog.messages if "--compatibility-mode" in m]
    assert path in line and name in line and "medium" in line
    told = server.served.health()["api"]["compatibility"]
    assert told == {"mode": "reasoning", "adjusted": {name: 2}}


def test_one_field_of_two_endpoints_is_one_line_in_the_log(caplog):
    noted = compatibility.Adjustments("reasoning")
    with caplog.at_level("WARNING"):
        for path in BODIES:
            noted.note(path, {"chat_template_kwargs.reasoning_effort": "high"})
    assert len(caplog.messages) == 1
    assert noted.describe()["adjusted"] == {"chat_template_kwargs.reasoning_effort": 3}


ON_OFF = ("on", "off")


@pytest.mark.parametrize(
    "own",
    [
        {"reasoning_a\r\nset-cookie: b=1": "low"},
        {"reasoning_\u20ac": "low"},
        {"reasoning_strength": "low\r\nset-cookie: b=1"},
    ],
    ids=["name", "no latin", "value"],
)
def test_nothing_that_a_client_makes_up_gets_into_a_header(server, own):
    body = {"messages": USER, "max_tokens": 1, "chat_template_kwargs": own}
    for tok in (SwitchTokenizer(), PlainTokenizer(), LevelTokenizer()):
        server.served.tokenizer = tok
        headers, _ = post(server, "/v1/chat/completions", body)
        assert "set-cookie" not in headers
        told = headers.get(compatibility.HEADER)
        names = [None] + [
            f"chat_template_kwargs.reasoning_strength={v}" for v in ON_OFF
        ]
        assert told in names
    with pytest.raises(ValueError, match="not for a header"):
        compatibility.header({"a\r\nb": "c"})


def test_a_count_of_tokens_says_so_too(server):
    body = {k: v for k, v in BODIES["/v1/messages"][0].items() if k != "max_tokens"}
    headers, _ = post(server, "/v1/messages/count_tokens?beta=true", body)
    assert headers[compatibility.HEADER] == "output_config.effort=medium"


def test_a_page_of_another_origin_can_read_the_header(server):
    server.served.allowed_origins = ("*",)
    body = {"messages": USER, "max_tokens": 1, "reasoning_effort": "low"}
    headers, _ = post(server, "/v1/chat/completions", body)
    assert headers["Access-Control-Expose-Headers"] == compatibility.HEADER


def test_an_answer_to_a_plain_request_has_no_such_header(server):
    body = {"messages": USER, "max_tokens": 1, "reasoning_effort": "medium"}
    headers, _ = post(server, "/v1/chat/completions", body)
    assert compatibility.HEADER not in headers
    assert server.served.health()["api"]["compatibility"]["adjusted"] == {}

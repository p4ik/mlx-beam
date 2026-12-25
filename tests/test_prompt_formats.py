"""What shared code asks a prompt format for, seen from outside: the same
request, sent to a model of each format."""

import json

import pytest

from mlx_beam import renderer
from mlx_beam._vendor.mlx_lm import tokenizer_utils
from mlx_beam.api import chat, messages, responses
from mlx_beam.api.defaults import RequestDefaults
from mlx_beam.api.errors import ApiError
from mlx_beam.api.text import TextAssembler
from mlx_beam.chat_formats import mistral_common
from tests.stub_tokenizer import StubTokenizer
from tests.test_qwen4_serving import write_format_files
from tests.test_renderer import wrapped

FORMATS = ["jinja", "mistral-common", "qwen4"]
TOOLS = [{"type": "function", "function": {"name": "calc", "parameters": {}}}]


@pytest.fixture(scope="module")
def tokenizers(tmp_path_factory):
    folder = write_format_files(tmp_path_factory.mktemp("qwen4_format"))
    (folder / "config.json").write_text(json.dumps({"model_type": "qwen4_moe"}))
    arguments = dict(renderer.choose(folder).tokenizer_kwargs)
    mistral = wrapped()
    mistral_common.install_tool_parser(mistral)  # as the start does
    return {
        "jinja": StubTokenizer(),
        "mistral-common": mistral,
        "qwen4": tokenizer_utils.load(folder, arguments),
    }


@pytest.fixture
def rendered(tokenizers, monkeypatch):
    """Renders a request with the model of a format; the messages it got."""

    def render(name, messages, **fields):
        tok, seen = tokenizers[name], []
        inner = getattr(tok, "_tokenizer", tok)
        original = inner.apply_chat_template

        def spy(conversation, *args, **kwargs):
            seen.append(json.loads(json.dumps(conversation)))
            return original(conversation, *args, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(inner, "apply_chat_template", spy, raising=False)
            req = chat.parse_chat_request({"messages": messages, **fields}, "m")
            chat.build_prompt(tok, req)
        return seen[-1]  # what is measured of a template renders before

    return render


@pytest.mark.parametrize("name", FORMATS)
def test_each_model_renders_through_its_format(tokenizers, name):
    assert renderer.prompt_format(tokenizers[name]).name == name


@pytest.mark.parametrize("name", FORMATS)
def test_only_qwen4_gets_the_text_parts_one_by_one(rendered, name):
    parts = [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]
    [message] = rendered(name, [{"role": "user", "content": parts}])
    assert message["content"] == (parts if name == "qwen4" else "ab")


@pytest.mark.parametrize("name", FORMATS)
def test_only_qwen4_refuses_a_switch_and_a_word_that_contradict(rendered, name):
    pair = {"enable_thinking": False, "reasoning_effort": "low"}
    messages = [{"role": "user", "content": "a"}]
    if name == "qwen4":
        with pytest.raises(ApiError, match="contradict"):
            rendered(name, messages, **pair)
    else:
        assert rendered(name, messages, **pair)


@pytest.mark.parametrize("name", FORMATS)
def test_only_mistral_common_gets_ids_of_nine_characters(rendered, name):
    call = {"type": "function", "function": {"name": "calc", "arguments": "{}"}}
    messages = [
        {"role": "user", "content": "a"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [{**call, "id": "call_0"}],
        },
        {"role": "tool", "tool_call_id": "call_0", "content": "1"},
    ]
    _, asked, answered = rendered(name, messages, tools=TOOLS)
    sent = asked["tool_calls"][0]["id"]
    assert sent == answered["tool_call_id"]
    assert (len(sent) == 9) is (name == "mistral-common")
    assert (sent == "call_0") is (name != "mistral-common")


@pytest.mark.parametrize("name", FORMATS)
def test_a_new_id_has_the_form_the_format_takes(tokenizers, name):
    parser = TextAssembler(tokenizers[name], prompt_tokens=[1])._parse_tools
    parser._parser = lambda text, tools: {"name": "calc", "arguments": {}}
    [call], _ = parser([("x", True)])
    if name == "mistral-common":
        assert len(call["id"]) == 9 and call["id"].isalnum()
    else:
        assert call["id"].startswith("call_")


@pytest.mark.parametrize("name", FORMATS)
@pytest.mark.parametrize(
    "settings",
    [
        {"chat_template": "{{ 'a' * 9 }}"},
        {"truncation": True, "max_length": 3},
        {"max_length": 3},
        {"return_dict": True},
        {"tokenizer_kwargs": {"max_length": 3}},
    ],
    ids=str,
)
def test_a_setting_of_the_renderer_is_refused_before_anything_renders(
    tokenizers, monkeypatch, name, settings
):
    tok, seen = tokenizers[name], []
    inner = getattr(tok, "_tokenizer", tok)
    monkeypatch.setattr(
        inner, "apply_chat_template", lambda *a, **k: seen.append(k), raising=False
    )
    turn = [{"role": "user", "content": "a"}]
    said = {"chat_template_kwargs": settings}
    for api, parse, body in (
        (chat, chat.parse_chat_request, {"messages": turn}),
        (messages, messages.parse_messages_request, {"messages": turn}),
        (responses, responses.parse_responses_request, {"input": "a"}),
    ):
        with pytest.raises(ApiError, match="is a setting of the renderer") as refused:
            api.to_generation_request(tok, parse({**body, **said}, "m"))
        assert refused.value.param == "chat_template_kwargs"
        # A server default the start would refuse renders nothing either.
        server = RequestDefaults(chat_template_args=settings)
        with pytest.raises(ApiError, match="--chat-template-args: ") as refused:
            api.to_generation_request(tok, parse(body, "m", server), server)
        assert refused.value.status == 500
    assert not seen

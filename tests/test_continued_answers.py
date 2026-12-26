"""The client writes the beginning of the answer and the model goes on with it:
on /v1/messages when the last message is the assistant's, on chat completions
with `continue_final_message`. What goes out is the continuation alone."""

import base64

import numpy as np
import pytest

from mlx_beam.api import chat, messages, responses
from mlx_beam.api.errors import ApiError
from mlx_beam.engine.thinking import ThinkingBudget
from mlx_beam.modalities import Built
from tests.test_own_turns import (
    CALL,
    GEMMA_CALL,
    MUSE_CALLS,
    QUESTION,
    TOKENIZERS,
    TOOLS,
    built,
    results_of,
    tokenizer,
    turn_of,
)
from tests.test_renderer import tekken, tekken_folder  # noqa: F401 - fixtures
from tests.test_stop_strings import FAMILIES, JSON_CALL, THINK_SPECIALS, events_of
from tests.test_system_inside import models  # noqa: F401 - a fixture

ALL = {**FAMILIES, "gemma, earlier": TOKENIZERS["gemma, earlier"]}
NAMES = [*ALL, "qwen4", "mistral-common"]
every_model = pytest.mark.parametrize("name", NAMES)
BOTH = {"messages": {}, "chat": {"continue_final_message": True}}
both_apis = pytest.mark.parametrize("api", BOTH)
# The head of the answer in the family's own form.
HEADS = {
    "gpt-oss": "<|start|>assistant<|channel|>final<|message|>",
    "muse": "<|start|>assistant to=user<|message|>",
    "muse 1.5": "<|start|>assistant to=user<|message|>",
    "gemma": "<|turn>model\n",
    "gemma, earlier": "<|turn>model\n",
    "think": "assistant: ",
    "qwen4": "<|im_start|>assistant\n<think></think>",
    "mistral-common": "[/INST]",
}


def tok_of(models, name):  # noqa: F811
    return ALL.get(name) or models[name]


def begun(tok, api, text, fields=(), before=()):
    """The request with `text` as the beginning of the answer, and its prompt."""
    turn = [*before, {"role": "assistant", "content": text}]
    return built(tok, api, turn, {**BOTH[api], **dict(fields)})


def gone_on(tok, api, req, prompt, more, **kw):
    """The response when the model goes on with the ids or the text `more`."""
    ids = list(tok.encode(more) if isinstance(more, str) else more)
    if ids[-1] not in tok.eos_token_ids:
        ids.append(next(iter(tok.eos_token_ids)))
    module = chat if api == "chat" else messages
    responder = getattr(
        module, "ChatResponder" if api == "chat" else "MessagesResponder"
    )(tok, req, prompt, **kw)
    # As the server does once the prompt is built.
    req.let_go()
    events = events_of(type("Ids", (), {"encode": lambda self, w: w})(), ids)
    out = responder.complete(iter(events), 0)
    if api == "messages":
        kinds = [(b["type"], b.get("text")) for b in out["content"]]
        return kinds, out["stop_reason"], out["stop_sequence"]
    message = out["choices"][0]["message"]
    assert not message.get("reasoning")
    kinds = [("text", message["content"])] if message["content"] else []
    kinds += [("tool_use", None)] * len(message.get("tool_calls") or ())
    return kinds, out["choices"][0]["finish_reason"], responder.assembler.stopped_word


def ids_behind(tok, begun_with, more):
    """The ids of `more` as the model writes them behind the text."""
    whole, head = (tok.encode(w) for w in (begun_with + more, begun_with))
    assert whole[: len(head)] == head
    return whole[len(head) :]


@both_apis
@every_model
def test_only_the_continuation_goes_out(models, name, api):  # noqa: F811
    tok = tok_of(models, name)
    req, prompt = begun(tok, api, "The answer is")
    text = tok.decode(prompt)
    assert text.endswith(HEADS[name] + "The answer is")
    more = ids_behind(tok, "The answer is", " (C) formic.")
    kinds, _, _ = gone_on(tok, api, req, prompt, more)
    # With the space between the two words.
    assert kinds == [("text", " (C) formic.")]


@every_model
def test_chat_begins_a_new_answer_without_the_field(models, name):  # noqa: F811
    tok = tok_of(models, name)
    turn = {"role": "assistant", "content": "The answer is"}
    if name == "mistral-common":  # its validator takes none at the end
        with pytest.raises(ApiError):
            built(tok, "chat", [turn])
        return
    text = tok.decode(built(tok, "chat", [turn])[1])
    asked = tok.decode(built(tok, "chat")[1])
    head = asked[asked.rindex("Weather?") :].partition("assistant")[2][-12:]
    assert not text.endswith("The answer is") and text.endswith(head)


@both_apis
@pytest.mark.parametrize("begins", ["Hello ", "List:\n\n", " \tHello\n "])
@every_model
def test_white_space_at_the_end_stays(models, name, begins, api):  # noqa: F811
    """As the client wrote it: its text and the model's fit together."""
    tok = tok_of(models, name)
    text = tok.decode(begun(tok, api, begins)[1])
    assert text.endswith(begins.lstrip())


class ByteTokens:
    """A token for each byte."""

    def encode(self, text, add_special_tokens=False):
        return list(text.encode())

    def decode(self, ids):
        return bytes(ids).decode("utf-8", "replace")


@pytest.mark.parametrize("last", ["x", "é", "🦙", "🦙🦙", "✅", "\ufffd", "❤\ufe0f"])
@pytest.mark.parametrize("space", [" ", "\n", " \n\n", "\u3000", "\u3000 \n", " " * 9])
@pytest.mark.parametrize("cut", ["nothing", "all", "the last"])
def test_white_space_behind_a_character_of_several_tokens_stays_once(last, space, cut):
    tok = ByteTokens()
    written = f"Hi {last}{space}"
    kept = {"nothing": space, "all": "", "the last": space[:-1]}[cut]
    tokens = tok.encode(f"Hi {last}{kept}")
    whole = [*tokens, *chat._cut_space(tok, written, tokens)]
    assert tok.decode(whole) == written


@both_apis
@every_model
def test_the_answer_has_begun_so_there_is_no_thinking(models, name, api):  # noqa: F811
    """Asked for, bounded or switched off, also where the template has no switch;
    a marker the model writes is its text."""
    tok = tok_of(models, name)
    on = {"thinking": {"type": "enabled", "budget_tokens": 1024}}
    none = {"thinking": {"type": "enabled", "budget_tokens": 0}}
    off = {"thinking": {"type": "disabled"}}
    if api == "chat":
        on = {"enable_thinking": True, "max_reasoning_tokens": 1024}
        none = {"enable_thinking": True, "max_reasoning_tokens": 0}
        off = {"enable_thinking": False}
    module = chat if api == "chat" else messages
    for fields in (on, none, off, {"max_tokens": 2}):
        # Without the switch that `built` sets.
        req, prompt = begun(tok, api, "Yes, <", {"chat_template_kwargs": {}, **fields})
        assert tok.decode(prompt).endswith(HEADS[name] + "Yes, <")
        generation = module.to_generation_request(tok, req)
        assert tok.decode(generation.tokens).endswith(HEADS[name] + "Yes, <")
        limits = generation.reasoning
        if limits is None:
            continue
        assert not limits.seeded and not limits.head_to_come
        tracker = ThinkingBudget(limits)
        for token in tok.encode("that is it. " * 9):
            tracker.observe(token, None)
        assert tracker.reasoning_tokens == 0 and not tracker.last_forced


@both_apis
@pytest.mark.parametrize("begins", ["Use ", "Use <think> "])
def test_a_marker_behind_the_beginning_is_text(begins, api):
    tok, said = ALL["think"], "<think> and </think>."
    req, prompt = begun(tok, api, begins)
    module = chat if api == "chat" else messages
    tracker = ThinkingBudget(module.to_generation_request(tok, req).reasoning)
    for token in tok.encode(said):
        tracker.observe(token, None)
    assert tracker.reasoning_tokens == 0
    assert gone_on(tok, api, req, prompt, said)[0] == [("text", said)]


@pytest.mark.parametrize(
    "name, why, answer",
    [
        (
            "gpt-oss",
            "<|end|><|start|>assistant<|channel|>analysis<|message|>Hm.",
            "<|end|><|start|>assistant<|channel|>final<|message|>So.",
        ),
        (
            "muse 1.5",
            "<|eom|><|start|>assistant to=self<|message|>Hm.",
            "<|eom|><|start|>assistant to=user<|message|>So.",
        ),
        ("gemma", "<|channel>thought\nHm.", "<channel|>So."),
    ],
)
def test_reasoning_that_the_model_writes_behind_the_text_is_reasoning(
    name, why, answer
):
    """Where it can: in these families a message or a block says so."""
    tok = ALL[name]
    req, prompt = begun(tok, "messages", "It is")
    written = " so." + why + answer
    tracker = ThinkingBudget(messages.to_generation_request(tok, req).reasoning)
    for token in tok.encode(written):
        tracker.observe(token, None)
    assert tracker.reasoning_tokens > 0 and not tracker.in_reasoning
    kinds = gone_on(tok, "messages", req, prompt, written)[0]
    assert [k for k, _ in kinds] == ["text", "thinking", "text"]
    assert kinds[0] == ("text", " so.") and kinds[2] == ("text", "So.")


@both_apis
@pytest.mark.parametrize("name", ["gpt-oss", "muse 1.5", "gemma", "think"])
def test_reasoning_in_front_of_the_text_stays_in_the_turn(name, api):
    tok = ALL[name]
    turn = turn_of(api, ("why", "Plan."), ("text", "It is"))
    text = tok.decode(built(tok, api, turn, BOTH[api])[1])
    assert text.endswith("It is")
    if name != "think":  # this template writes none
        assert "Plan." in text[text.rindex("Weather?") :]


@both_apis
@pytest.mark.parametrize(
    "name, call",
    [
        ("gpt-oss", "<|end|><|start|>assistant" + CALL),
        ("muse 1.5", "<|eom|><|start|>assistant" + MUSE_CALLS),
        ("gemma", GEMMA_CALL),
        ("think", f"<tool_call>{JSON_CALL}</tool_call>"),
    ],
)
def test_a_call_can_follow_the_text(name, call, api):
    tok = ALL[name]
    req, prompt = begun(tok, api, "I look")
    kinds, end, _ = gone_on(tok, api, req, prompt, " it up." + call)
    assert kinds == [("text", " it up."), ("tool_use", None)]
    assert end in ("tool_calls", "tool_use")


@both_apis
def test_a_stop_string_counts_in_the_continuation_alone(api):
    tok = ALL["think"]
    key = "stop" if api == "chat" else "stop_sequences"
    req, prompt = begun(tok, api, "One.\nTw", {key: ["\n", "Two"]})
    kinds, _, word = gone_on(tok, api, req, prompt, "o.\nThree.")
    assert (kinds, word) == ([("text", "o.")], "\n")


@every_model
def test_the_prompt_ahead_of_the_answer_is_the_same(models, name):  # noqa: F811
    """So the prompt cache serves it, and the next turn, which a template can write
    without what stands ahead of the text, goes on from the same boundary."""
    tok = tok_of(models, name)
    plain = built(tok, "messages")[1]
    req, prompt = begun(tok, "messages", "The answer is")
    start = req.chat.assistant_start
    assert 0 < start < len(prompt) and prompt[:start] == plain[:start]
    gen = messages.to_generation_request(tok, req)
    assert gen.resume_at == start
    assert gen.boundaries == [start]
    counted = messages.count_tokens(tok, begun(tok, "messages", "The answer is")[0])
    assert counted == {"input_tokens": len(prompt)}


@pytest.mark.parametrize(
    "turns, fields, param, why",
    [
        ([], {}, "continue_final_message", "at the end of messages"),
        (turn_of("chat", ("text", " \n")), {}, "continue_final_message", "with text"),
        (
            turn_of("chat", ("text", "I look."), ("call", "call00001", "get_weather")),
            {},
            "continue_final_message",
            "without tool calls",
        ),
        (
            [
                *turn_of("chat", ("text", "Yes")),
                {"role": "system", "content": "Brief."},
            ],
            {},
            "continue_final_message",
            "at the end of messages",
        ),
        (
            turn_of("chat", ("text", "Yes")),
            {"add_generation_prompt": True},
            "add_generation_prompt",
            "begins a new answer",
        ),
        (
            turn_of("chat", ("text", "Yes")),
            {"continue_final_message": False, "add_generation_prompt": False},
            "add_generation_prompt",
            "send continue_final_message: true",
        ),
        (
            turn_of("chat", ("text", "Yes")),
            {"continue_final_message": "yes"},
            "continue_final_message",
            "must be true or false",
        ),
    ],
)
def test_chat_says_what_it_cannot_go_on_with(turns, fields, param, why):
    body = {"messages": [QUESTION, *turns], "tools": TOOLS}
    body |= {"continue_final_message": True, **fields}
    with pytest.raises(ApiError, match=why) as refused:
        chat.parse_chat_request(body, "m")
    assert refused.value.status == 400 and refused.value.param == param


def test_the_pair_that_vllm_clients_send_is_served():
    fields = {"add_generation_prompt": False}
    text = ALL["think"].decode(begun(ALL["think"], "chat", "Yes", fields)[1])
    assert text.endswith("Yes")
    fields = {"continue_final_message": False, "add_generation_prompt": True}
    text = ALL["think"].decode(built(ALL["think"], "chat", (), fields)[1])
    assert text.endswith("<think>\n")


@pytest.mark.parametrize(
    "turn",
    [
        turn_of("messages", ("text", "I look."), ("call", "call00001", "get_weather")),
        turn_of("messages", ("why", "Hm.")),
        turn_of("messages", ("text", " ")),
        turn_of("messages", ("text", "I think."), ("why", "Hm.")),
    ],
    ids=["call", "reasoning", "nothing", "reasoning behind the text"],
)
def test_messages_begins_a_new_turn_where_there_is_no_text_to_go_on_with(turn):
    tok = ALL["gemma"]
    req, prompt = built(tok, "messages", turn)
    assert not req.chat.goes_on
    results = results_of("messages", call00001="sunny")
    assert not built(tok, "messages", [*turn, *results])[0].chat.goes_on
    assert prompt


@both_apis
@pytest.mark.parametrize(
    "written",
    [
        # The text is cut, or only the text before the last question is written.
        "{{ m.content[:3] }}",
        "{% if not loop.last %}{{ m.content }}{% endif %}",
    ],
)
def test_a_template_that_cannot_write_it_is_a_400_with_the_reason(written, api):
    template = (
        "{% for m in messages %}{% if m.role == 'user' %}{{ m.content }}"
        f"{{% else %}}{written}{{% endif %}}{{% endfor %}}"
        "{{ tools | tojson }}{% for tool_call in [] %}<tool_call>{{ tool_call.name }}"
        "{% endfor %}{% if enable_thinking %}{% endif %}<think>\n"
    )
    tok = tokenizer(THINK_SPECIALS, template, "<|im_end|>")
    with pytest.raises(ApiError, match="changes or leaves out the text") as refused:
        begun(tok, api, "The answer is")
    assert refused.value.status == 400
    assert refused.value.param == (
        "messages" if api == "messages" else "continue_final_message"
    )


class TrimmingFrontend:
    """Images for a text model that reads three positions per token; the template
    cuts white space at the end."""

    def __init__(self, tok):
        self.tok = tok

    def build(self, messages, images, kwargs, max_image_tokens=None):
        assert kwargs["continue_final_message"]
        text = "look" + messages[-1]["content"].rstrip()
        return Built([self.tok.encode(text)], [], 1)

    def positions(self, built):
        return np.stack([np.arange(len(built.tokens)) - 2] * 3), -2

    def encode(self, built, proceed):
        return []


@both_apis
def test_white_space_at_the_end_stays_with_an_image(api):
    tok = ALL["think"]
    data = base64.b64encode(b"png").decode()
    part = {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{data}"}}
    if api == "messages":
        source = {"type": "base64", "media_type": "image/png", "data": data}
        part = {"type": "image", "source": source}
    body = {
        "messages": [
            {"role": "user", "content": [part]},
            {"role": "assistant", "content": "Yes \n"},
        ],
        "max_tokens": 9,
        **BOTH[api],
    }
    module = chat if api == "chat" else messages
    parse = getattr(module, f"parse_{'chat' if api == 'chat' else 'messages'}_request")
    req = parse(body, "m", vision=True)
    built = module.to_generation_request(tok, req, frontend=TrimmingFrontend(tok))
    assert tok.decode(built.tokens).endswith("Yes \n")
    at = [i - 2 for i in range(len(built.tokens))]
    assert built.positions.tolist() == [at] * 3 and built.rope_delta == -2


def test_responses_begins_a_new_answer():
    """This API has no such request; the items are the conversation so far."""
    tok = ALL["gemma"]
    item = {"type": "message", "role": "assistant", "content": "The answer is"}
    req = responses.parse_responses_request({"input": [QUESTION, item]}, "m")
    prompt = tok.decode(responses.to_generation_request(tok, req).tokens)
    assert not prompt.endswith("The answer is")

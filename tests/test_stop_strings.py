"""The client's stop strings end the answer where the client would see them: in
its text, not in reasoning, a call or a marker. What ends it is named."""

import json
import random
import sys

import pytest

from mlx_beam._vendor.mlx_lm.tokenizer_utils import BPEStreamingDetokenizer
from mlx_beam.api import chat, completions, messages
from mlx_beam.api.errors import ApiError
from mlx_beam.api.text import TextAssembler
from mlx_beam.engine.request import TokenEvent
from tests.stub_tokenizer import EOS, THINK_START, TOOL_START, StubTokenizer
from tests.test_families import (
    FRAME,
    HARMONY,
    TOOLS,
    EuroScriptTokenizer,
    _split_specials,
)
from tests.test_own_turns import (
    CALL,
    GEMMA_CALL,
    MUSE_CALLS,
    ON,
    QUESTION,
    TOKENIZERS,
    built,
    tokenizer,
)

THINK_SPECIALS = ("<think>", "</think>", "<tool_call>", "</tool_call>", "<|im_end|>")
PLAIN = (
    "{% for m in messages %}{{ m.role }}: {{ m.content }}\n"
    "{% for tool_call in m.tool_calls or [] %}<tool_call>\n"
    "{{ {'name': tool_call.name, 'arguments': tool_call.arguments} | tojson }}\n"
    "</tool_call>{% endfor %}{% endfor %}{{ tools | tojson }}"
    "{% if add_generation_prompt %}<think>\n"
    "{% if enable_thinking is false %}\n</think>\n\n{% endif %}{% endif %}"
)
FAMILIES = {
    **{name: TOKENIZERS[name] for name in ("gpt-oss", "muse", "muse 1.5", "gemma")},
    "think": tokenizer(THINK_SPECIALS, PLAIN, "<|im_end|>"),
}
JSON_CALL = '{"name": "get_weather", "arguments": {"city": "Oslo"}}'
# Reasoning, text and a call as each family writes them, `@` in place of the
# text, and its last token.
WRITES = {
    "gpt-oss": (
        "<|channel|>analysis<|message|>@" + ON,
        "<|channel|>final<|message|>@",
        "<|channel|>commentary<|message|>@" + ON + CALL.removesuffix("<|call|>"),
        ("<|return|>", "<|call|>"),
    ),
    "muse": (
        " to=self<|message|>@<|eom|><|start|>assistant",
        " to=user<|message|>@",
        " to=user<|message|>@<|eom|><|start|>assistant" + MUSE_CALLS,
        ("<|eot|>", "<|eot|>"),
    ),
    "gemma": (
        "<|channel>thought\n@\n<channel|>",
        "@",
        "@" + GEMMA_CALL,
        ("<turn|>", "<|tool_response>"),
    ),
    "think": (
        "@\n</think>\n\n",
        "@",
        "@<tool_call>\n" + JSON_CALL + "\n</tool_call>",
        ("<|im_end|>", "<|im_end|>"),
    ),
}
WRITES["muse 1.5"] = WRITES["muse"]
# The recipient behind the channel.
NAMED_CALL = (
    "<|channel|>commentary to=functions.get_weather <|constrain|>json<|message|>"
    '{"city": "Oslo"}<|call|>'
)
every_family = pytest.mark.parametrize("family", FAMILIES)
every_way = pytest.mark.parametrize("stream", [False, True], ids=["whole", "stream"])


def events_of(tok, written, finish="stop"):
    ids = tok.encode(written)
    return [
        TokenEvent(t, -0.1, finish if i == len(ids) - 1 else None)
        for i, t in enumerate(ids)
    ]


def said(tok, api, written, stop, stream=False, **kw):
    """The answer to a model that writes `written`: its reasoning, text, calls,
    how it ended, the stop string named, and the text its logprobs spell."""
    fields = {"stop" if api == "chat" else "stop_sequences": stop, "stream": stream}
    if api == "chat":
        fields["logprobs"] = True
    req, prompt = built(tok, api, fields=fields)
    events = iter(events_of(tok, written))
    if api == "messages":
        responder = messages.MessagesResponder(tok, req, prompt, **kw)
        out = responder.complete(events, 0)
        blocks = out["content"]
        return (
            "".join(b["thinking"] for b in blocks if b["type"] == "thinking"),
            "".join(b["text"] for b in blocks if b["type"] == "text"),
            [b["name"] for b in blocks if b["type"] == "tool_use"],
            out["stop_reason"],
            out["stop_sequence"],
            None,
        )
    responder = chat.ChatResponder(tok, req, prompt, **kw)
    if stream:
        choices = [c["choices"][0] for c in responder.stream(events, 0)]
        deltas = [c["delta"] for c in choices]
        listed = [e for c in choices for e in c["logprobs"]["content"]]
        end = choices[-1]["finish_reason"]
    else:
        choice = responder.complete(events, 0)["choices"][0]
        deltas, end = [choice["message"]], choice["finish_reason"]
        listed = choice["logprobs"]["content"]
    return (
        "".join(d.get("reasoning") or "" for d in deltas),
        "".join(d.get("content") or "" for d in deltas),
        [c["function"]["name"] for d in deltas for c in d.get("tool_calls") or ()],
        end,
        responder.assembler.stopped_word,
        "".join(e["token"] for e in listed),
    )


@every_way
@pytest.mark.parametrize("api", ["chat", "messages"])
@every_family
def test_a_stop_string_ends_the_answer_and_not_the_reasoning(family, api, stream):
    """`\\n` stands in the reasoning, in Gemma's label, and around the end marker
    of a plain block as well: those line breaks end nothing."""
    tok = FAMILIES[family]
    think, answer, _, (end, _) = WRITES[family]
    written = (
        think.replace("@", "One.\nTwo.") + answer.replace("@", "It is 4.\nDone.") + end
    )
    reasoning, content, calls, reason, word, listed = said(
        tok, api, written, ["\n"], stream
    )
    assert reasoning.startswith("One.\nTwo.") and not calls
    assert (content.lstrip("\n"), word) == ("It is 4.", "\n")
    assert reason == ("stop" if api == "chat" else "stop_sequence")
    assert listed in (content, None)


@every_way
@pytest.mark.parametrize("api", ["chat", "messages"])
@pytest.mark.parametrize("stop", ["Oslo", "city", "get_weather", "_call", "functions"])
@every_family
def test_a_stop_string_does_not_cut_a_call(family, stop, api, stream):
    tok = FAMILIES[family]
    think, _, call, (_, end) = WRITES[family]
    written = think.replace("@", "Hm.") + call.replace("@", "I look.") + end
    reasoning, content, calls, reason, word, listed = said(
        tok, api, written, [stop], stream
    )
    assert (reasoning.strip(), content.strip(), calls) == (
        *("Hm.", "I look."),
        ["get_weather"],
    )
    assert (reason, word) == ("tool_calls" if api == "chat" else "tool_use", None)
    assert listed in (content, None)


@every_family
def test_a_marker_no_client_sees_is_no_stop_string(family):
    """A client may name the markers it knows; the answer goes on."""
    tok = FAMILIES[family]
    think, answer, _, (end, _) = WRITES[family]
    written = think.replace("@", "Hm.") + answer.replace("@", "Yes.") + end
    markers = [w for w in tok._tokenizer._specials if w in written and w != end]
    _, content, _, reason, word, _ = said(tok, "chat", written, markers)
    assert (content.strip(), reason, word) == ("Yes.", "stop", None)


@every_family
def test_reasoning_in_the_text_ends_at_a_stop_string_too(family):
    """`--reasoning-field none`: the client sees the block as the answer."""
    tok = FAMILIES[family]
    think, answer, _, (end, _) = WRITES[family]
    written = think.replace("@", "One.\nHALT") + answer.replace("@", "Yes.") + end
    kw = {"reasoning_field": "none"}
    reasoning, content, _, reason, word, listed = said(
        tok, "chat", written, ["HALT"], **kw
    )
    assert reasoning == "" and content.endswith("One.\n")
    assert (reason, word) == ("stop", "HALT")
    # The opener the prompt wrote is no token of the model.
    assert content.endswith(listed)


@pytest.mark.parametrize(
    "written, stops, content, word",
    [
        ("\n\nYes.\n\nNo.", ["\n\n"], "\n\nYes.", "\n\n"),
        ("\n\nUser: x", ["\n", "\nUser:"], "\n", "\nUser:"),
        ("\n\n", ["\n"], "\n\n", None),
        (f"\n<tool_call>{JSON_CALL}</tool_call>\nYes.\nNo.", ["\n"], "\n\nYes.", "\n"),
        (
            f"Hm.<tool_call>{JSON_CALL}</tool_call>\nYes.\nNo.",
            ["\n"],
            "Hm.\nYes.",
            "\n",
        ),
    ],
)
def test_the_line_breaks_behind_a_block_or_a_call_end_nothing(
    written, stops, content, word
):
    """The model writes them there every time. With text they are a stop string."""
    tok = FAMILIES["think"]
    got = said(tok, "chat", f"Hm.\n</think>{written}<|im_end|>", stops)
    assert (got[1], got[4]) == (content, word) and got[5] == content


@pytest.mark.parametrize(
    "stops", [["\n"], ["\n\nHuman:"], ["\n", "\n\nX"], ["\n\n\n", "\n", "ab"]]
)
@pytest.mark.parametrize(
    "before",
    ["Hm.</think>", f"<tool_call>{JSON_CALL}</tool_call>"],
    ids=["why", "call"],
)
def test_no_more_is_held_than_can_begin_a_stop_string(before, stops):
    tok = FAMILIES["think"]
    asm = TextAssembler(
        tok, prompt_tokens=tok.encode("<think>"), stop_words=stops, tools=TOOLS
    )
    for token in tok.encode(before):
        asm.feed(TokenEvent(token, -0.1))
    content, longest = "", max(map(len, stops))
    for token in tok.encode("\n" * 300 + "Yes."):
        content += asm.feed(TokenEvent(token, -0.1)).content
        assert len(asm._match[3]) < longest
        assert len(asm._spans) <= longest and len(asm._fates) <= 4
    assert content == "\n" * 300 + "Yes." and not asm.stopped


def test_line_breaks_are_read_in_step_with_their_number():
    """Each token goes over the held text once, not once for each break in it."""
    tok = FAMILIES["think"]

    def calls(breaks):
        stops = ["\n", "\n" * 1000 + "X"]
        asm = TextAssembler(tok, prompt_tokens=tok.encode("<think>"), stop_words=stops)
        for token in tok.encode("Hm.</think>"):
            asm.feed(TokenEvent(token, -0.1))
        count = 0

        def profile(frame, event, arg):
            nonlocal count
            count += 1

        tokens = tok.encode("\n" * breaks)
        sys.setprofile(profile)
        try:
            for token in tokens:
                asm.feed(TokenEvent(token, -0.1))
        finally:
            sys.setprofile(None)
        assert len(asm._match[3]) == breaks
        return count

    assert calls(400) < 5 * calls(100)


def test_a_line_break_that_ends_nothing_can_begin_a_longer_stop_string():
    tok = FAMILIES["think"]
    stops = ["\n\n\n", "\n\nX"]
    asm = TextAssembler(tok, prompt_tokens=tok.encode("<think>"), stop_words=stops)
    content = ""
    for token in tok.encode("Hm.</think>" + "\n" * 5 + "X"):
        content += asm.feed(TokenEvent(token, -0.1)).content
    assert (content, asm.stopped_word) == ("\n" * 3, "\n\nX")


def test_a_long_held_text_is_one_piece():
    tok = FAMILIES["think"]
    stop = "ab" * 150 + "X"
    asm = TextAssembler(tok, prompt_tokens=tok.encode("</think>"), stop_words=[stop])
    for token in tok.encode("ok " + "ab" * 150):
        delta = asm.feed(TokenEvent(token, -0.1))
        assert len(asm._fates) <= 3
    assert not delta.content
    assert asm.feed(TokenEvent(tok.encode("!")[0], -0.1)).content == stop[:-1] + "!"
    assert all(known for _, known in asm.pending_events)


def ends_at(text: str, stops: list[str]) -> tuple[str, str | None]:
    """The rule itself: the first stop string to end, the longest that ends
    there."""
    for end in range(1, len(text) + 1):
        done = [w for w in stops if w and text[:end].endswith(w)]
        if done:
            word = max(done, key=len)
            return text[: end - len(word)], word
    return text, None


@pytest.mark.parametrize("seed", range(6))
def test_the_first_stop_string_to_end_is_the_one_that_is_named(seed):
    """Whatever the token edges are; text and log probabilities agree."""
    rnd = random.Random(seed)
    for _ in range(150):
        tok = StubTokenizer()
        words = ["".join(rnd.choices("ab\n", k=rnd.randint(1, 4))) for _ in range(6)]
        stops = ["".join(rnd.choices("ab\n", k=rnd.randint(0, 4))) for _ in range(3)]
        tok._words[30:36] = words
        asm = TextAssembler(tok, prompt_tokens=[6, 1, 7], stop_words=stops)
        ends = [*[None] * 5, rnd.choice(["length", None])]
        evs = [TokenEvent(30 + i, -0.1, end) for i, end in enumerate(ends)]
        evs += [TokenEvent(EOS, -0.1, "stop")] * (ends[-1] is None)
        content = "".join(asm.feed(e).content for e in evs)
        want, word = ends_at("".join(words), stops)
        assert (content, asm.stopped_word) == (want, word), (words, stops)
        # The tokens with text in the content, in the order of the stream.
        begins = [len("".join(words[:i])) for i in range(6)]
        shown = [begin < len(want) for begin in begins]
        listed = {e.token: known for e, known in asm.pending_events if e.token != EOS}
        assert list(listed.values()) == shown[: len(listed)]
        assert sum(listed.values()) == sum(shown)


def test_a_token_without_text_leaves_what_is_held_as_it_is():
    tok = StubTokenizer()
    tok._words[30:33] = ["ab", "", "cX"]
    for stop, content, shown in (("bc", "a", [1, 0, 0]), ("bd", "abcX", [1, 0, 1])):
        asm = TextAssembler(tok, prompt_tokens=[6, 1, 7], stop_words=[stop])
        evs = [TokenEvent(t, -0.1, "length" if t == 32 else None) for t in (30, 31, 32)]
        assert "".join(asm.feed(e).content for e in evs) == content
        assert [known for _, known in asm.pending_events] == list(map(bool, shown))


@pytest.mark.parametrize("api", ["chat", "messages", "completions"])
def test_the_engine_gets_the_stop_tokens_alone(api):
    """It cannot tell the answer from the rest."""
    tok = StubTokenizer()
    if api == "completions":
        body = {"prompt": "w1", "stop": ["w20", "w20 w34"]}
        req = completions.parse_completion_request(body, "m")
        gen = completions.to_generation_request(tok, req)
    else:
        module = {"chat": chat, "messages": messages}[api]
        body = {"messages": [{"role": "user", "content": "w1"}], "max_tokens": 9}
        body["stop" if api == "chat" else "stop_sequences"] = ["w20", "w20 w34"]
        req = getattr(module, f"parse_{api}_request")(body, "m")
        gen = module.to_generation_request(tok, req)
    assert gen.stop_sequences == [(EOS,)]


@pytest.mark.parametrize("api", ["chat", "messages", "completions"])
def test_half_of_a_character_as_a_stop_string_is_a_400(api):
    module = {"chat": chat, "messages": messages, "completions": completions}[api]
    field = "stop_sequences" if api == "messages" else "stop"
    body = {"max_tokens": 9, field: ["ok", "\ud83d"]}
    body |= {"prompt": "x"} if api == "completions" else {"messages": [QUESTION]}
    kind = "completion" if api == "completions" else api
    with pytest.raises(ApiError, match="half of a character") as refused:
        getattr(module, f"parse_{kind}_request")(body, "m")
    assert refused.value.param == field


@pytest.mark.parametrize(
    "pieces, stops, content, word",
    [
        (["a", "</think>", "b"], ["nk>b"], "a</thi", "nk>b"),
        (["a", "</think>", "b"], ["zz", "</think>b"], "a", "</think>b"),
        (["<think>", "x", "</think>"], ["x</think>"], "<think>", "x</think>"),
        (["<tool_call>", "x"], ["call>x"], "<tool_", "call>x"),
    ],
)
def test_on_the_raw_endpoint_a_marker_is_text(pieces, stops, content, word):
    tok = FAMILIES["think"]
    body = {"prompt": "x", "stop": stops, "logprobs": 0}
    req = completions.parse_completion_request(body, "m")
    responder = completions.CompletionResponder(tok, req, tok.encode("x"))
    events = events_of(tok, "".join(pieces) + "<|im_end|>")
    choice = responder.complete(iter(events), 0)["choices"][0]
    assert (choice["text"], choice["finish_reason"]) == (content, "stop")
    assert responder.assembler.stopped_word == word


def test_a_stop_string_does_not_go_across_what_stands_between_two_texts():
    """The model did not write it: a call or another message is between."""
    tok = FAMILIES["think"]
    call = "<tool_call>" + JSON_CALL + "</tool_call>"
    written = f"Hm.</think>abc{call}def<|im_end|>"
    _, content, calls, reason, word, _ = said(tok, "chat", written, ["cd"])
    assert (content, calls, word) == ("abcdef", ["get_weather"], None)
    tok = FAMILIES["gpt-oss"]
    note = "<|channel|>commentary<|message|>ab" + ON
    written = note + "<|channel|>final<|message|>cd<|return|>"
    _, content, _, _, word, _ = said(tok, "chat", written, ["bc", "b\nc", "\n"])
    assert (content, word) == ("ab\ncd", None)


def test_text_held_for_a_stop_string_goes_out_ahead_of_a_call():
    tok = FAMILIES["think"]
    req, prompt = built(tok, "messages", fields={"stop_sequences": ["abcX"]})
    written = "Hm.</think>ab<tool_call>" + JSON_CALL + "</tool_call><|im_end|>"
    responder = messages.MessagesResponder(tok, req, prompt)
    blocks = responder.complete(iter(events_of(tok, written)), 0)["content"]
    assert [b["type"] for b in blocks] == ["thinking", "text", "tool_use"]


@pytest.mark.parametrize(
    "family, written, route, kinds",
    [
        (
            "gemma",
            "ab<|channel>thought\nHm.<channel|>cd<turn|>",
            True,
            ["text", "thinking", "text"],
        ),
        ("gpt-oss", "ab" + NAMED_CALL, True, ["text", "tool_use"]),
        ("gpt-oss", "ab" + NAMED_CALL, False, ["text", "tool_use"]),
    ],
    ids=["reasoning", "call", "call-inline"],
)
def test_text_held_for_a_stop_string_goes_out_ahead_of_what_follows(
    family, written, route, kinds
):
    """Also where no other marker stands in front of the opener."""
    tok = FAMILIES[family]
    req, prompt = built(tok, "messages", fields={"stop_sequences": ["abcX"]})
    responder = messages.MessagesResponder(tok, req, prompt, route_thinking=route)
    out = responder.complete(iter(events_of(tok, written)), 0)["content"]
    assert [b["type"] for b in out] == kinds and out[0]["text"] == "ab"


def test_a_refused_call_is_text_and_ends_at_a_stop_string():
    tok = FAMILIES["think"]
    written = 'Hm.</think>I look.<tool_call>{"name": HALT}</tool_call>More.<|im_end|>'
    _, content, calls, reason, word, listed = said(tok, "chat", written, ["HALT"])
    assert content == listed == 'I look.<tool_call>{"name": ' and not calls
    assert (reason, word) == ("stop", "HALT")


@pytest.mark.parametrize("route", [True, False], ids=["routed", "inline"])
@pytest.mark.parametrize(
    "stop, content", [(" to=", ""), ("to=", " "), ("tion", " to=func")]
)
def test_a_refused_call_at_the_start_has_the_space_the_model_wrote(
    stop, content, route
):
    """The detokenizer drops it; the text that comes back has it."""
    pieces = [
        " to=",
        "functions.nope",
        "<|channel|>",
        "commentary",
        "<|message|>",
        "{no",
    ]
    tok = EuroScriptTokenizer(HARMONY, [*pieces, "<|call|>"])
    asm = TextAssembler(
        tok,
        prompt_tokens=tok.ids(FRAME),
        tools=TOOLS,
        stop_words=[stop],
        route_thinking=route,
    )
    ids = tok.ids([*pieces, "<|call|>"])
    text = "".join(asm.feed(TokenEvent(t, -0.1)).content for t in ids)
    assert (text, asm.stopped_word) == (content, stop)
    assert [known for _, known in asm.pending_events][1:] == [
        len(content) > 4,
        *[False] * (len(ids) - 2),
    ]


def test_a_space_the_tokenizer_holds_completes_a_stop_string_at_once():
    """No token more than the one that writes the end of it."""

    class Holding(StubTokenizer):
        @property
        def detokenizer(self):
            words = [w.replace(" ", "\u0120") for w in self._words]
            inner = type("Vocab", (), {"__len__": lambda _: len(words)})()
            inner.convert_ids_to_tokens = lambda ids: [words[i] for i in ids]
            return BPEStreamingDetokenizer(inner)

    tok = Holding()
    tok._words[30:33] = ["Yes.", " ", "No"]
    asm = TextAssembler(tok, prompt_tokens=[6, 1, 7], stop_words=[". "])
    first, second = (asm.feed(TokenEvent(t, -0.1)) for t in (30, 31))
    assert (first.content, second.content) == ("Yes", "")
    assert second.finish_reason == "stop" and asm.stopped_word == ". "
    asm = TextAssembler(tok, prompt_tokens=[6, 1, 7], stop_words=[". X"])
    deltas = [asm.feed(TokenEvent(t, -0.1)) for t in (30, 31, 32)]
    assert "".join(d.content for d in deltas) == "Yes. No" and not asm.stopped


def test_the_usage_counts_up_to_the_token_that_completes_the_stop_string():
    tok = StubTokenizer()
    body = {"messages": [{"role": "user", "content": "w1"}], "stop": "w11 w12"}
    req = chat.parse_chat_request(body, "m")
    responder = chat.ChatResponder(tok, req, [1])
    # What the engine computed before it heard of the end is read by nobody.
    events = iter([TokenEvent(t, -0.1) for t in (10, 11, 12, 13, 14)])
    out = responder.complete(events, 0)
    assert out["usage"]["completion_tokens"] == 3
    assert out["choices"][0]["message"]["content"] == "w10 "
    assert [e.token for e in events] == [13, 14]


@every_way
def test_a_stop_string_in_front_of_every_token_of_a_block_waits_for_the_answer(stream):
    tok = StubTokenizer()
    ids = [THINK_START, 10, 11, 61, 12, 10, 13]
    asm = TextAssembler(tok, prompt_tokens=[6, 1, 7], stop_words=["w10"])
    deltas = [asm.feed(TokenEvent(t, -0.1)) for t in ids]
    assert "".join(d.reasoning for d in deltas) == "w10 w11 "
    assert "".join(d.content for d in deltas) == "w12 "
    assert deltas[5].finish_reason == "stop"


@pytest.mark.parametrize("finish", ["length", "stop"])
def test_the_opener_of_a_call_the_output_ends_on_is_text(finish):
    """Nothing the model wrote is lost: the call was not begun."""
    tok = StubTokenizer()
    ids = [12, TOOL_START, *([EOS] if finish == "stop" else [])]
    asm = TextAssembler(tok, prompt_tokens=[6, 1, 7], tools=TOOLS)
    evs = [TokenEvent(t, -0.1, finish if t == ids[-1] else None) for t in ids]
    deltas = [asm.feed(e) for e in evs]
    assert "".join(d.content for d in deltas) == "w12 <tool_call>"
    assert [e.token for e, shown in asm.pending_events if shown] == [12, TOOL_START]


def test_the_families_write_what_this_file_says():
    """The scripts above are read as calls, so that the tests test something."""
    for family, tok in FAMILIES.items():
        _, _, call, (_, end) = WRITES[family]
        assert json.dumps(said(tok, "chat", call.replace("@", "") + end, [])[2]) == (
            '["get_weather"]'
        ), family
        assert _split_specials(end, tok._tokenizer._specials)

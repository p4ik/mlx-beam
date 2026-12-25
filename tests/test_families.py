"""Marker families with a message frame: Harmony (gpt-oss) and Muse (ATEM).

The reasoning, the answer and a tool call all sit behind a label - the
channel or the recipient - and the text assembler routes by what the label
says. The chat templates are the models' own (tests/fixtures/<model>/)."""

import json
import re
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from mlx_beam import families
from mlx_beam._vendor.mlx_lm import tokenizer_utils as tu
from mlx_beam._vendor.mlx_lm.tool_parsers import atem, gemma4, harmony
from mlx_beam.api import chat, messages, responses
from mlx_beam.api.default_request import check_default_request
from mlx_beam.api.defaults import RequestDefaults
from mlx_beam.api.errors import ApiError
from mlx_beam.api.reasoning import effort_capability
from mlx_beam.api.text import (
    TextAssembler,
    ToolCallParser,
    initial_state,
    route_label,
)
from mlx_beam.engine.request import TokenEvent
from mlx_beam.engine.thinking import ContextTooLong, ReasoningLimits, ThinkingBudget
from tests.stub_tokenizer import (
    CHANNEL_OPEN,
    LABEL,
    ChannelStubTokenizer,
    StubDetokenizer,
    StubTokenizer,
)
from tests.test_thinking import Seeding, Steps
from tests.tracked import limits_for, tracked_events

FIXTURES = Path(__file__).parent / "fixtures"


def chat_template(model: str) -> str:
    return (FIXTURES / model / "chat_template.jinja").read_text()


HARMONY_SPECIALS = (
    "<|start|>",
    "<|end|>",
    "<|message|>",
    "<|channel|>",
    "<|constrain|>",
    "<|return|>",
    "<|call|>",
)
MUSE_SPECIALS = ("<|start|>", "<|message|>", "<|eom|>", "<|eot|>", "<|begin_of_text|>")


class FakeHF:
    """Enough of a Hugging Face tokenizer for the wrapper's inference: a
    vocabulary of special tokens and words, a chat template, encode by
    whitespace with the specials as their own tokens."""

    def __init__(self, specials, template: str):
        self._specials = list(specials)
        self.chat_template = template
        self.eos_token_id = 0
        self._vocab = {t: i + 1 for i, t in enumerate(self._specials)}

    def get_vocab(self):
        return dict(self._vocab)

    def __len__(self):
        return len(self._vocab) + 1

    def get_chat_template(self, chat_template=None, tools=None):
        return self.chat_template

    def decode(self, ids, **kw):
        back = {i: t for t, i in self._vocab.items()}
        return " ".join(back.get(i, "?") for i in ids)

    def apply_chat_template(
        self, messages, add_generation_prompt=True, tokenize=True, **kw
    ):
        # The template rendered by jinja2 as transformers would render it.
        from jinja2 import Environment

        env = Environment()
        env.filters["tojson"] = lambda v: __import__("json").dumps(v)
        text = env.from_string(self.chat_template).render(
            messages=messages,
            add_generation_prompt=add_generation_prompt,
            bos_token="<|begin_of_text|>",
            raise_exception=lambda m: (_ for _ in ()).throw(ValueError(m)),
            strftime_now=lambda fmt: "2026-09-26",
            **kw,
        )
        return self.encode(text) if tokenize else text

    def encode(self, text, add_special_tokens=False):
        ids = []
        for piece in _split_specials(text, self._specials):
            if piece in self._vocab:
                ids.append(self._vocab[piece])
            else:
                for word in piece.split(" "):
                    ids.append(self._vocab.setdefault(word, len(self._vocab) + 1))
        return ids


def _split_specials(text, specials):
    out, buf = [], ""
    i = 0
    while i < len(text):
        for sp in specials:
            if text.startswith(sp, i):
                if buf:
                    out.append(buf)
                    buf = ""
                out.append(sp)
                i += len(sp)
                break
        else:
            buf += text[i]
            i += 1
    if buf:
        out.append(buf)
    return out


def wrapper(specials, template_name, cls=FakeHF):
    template = chat_template(template_name)
    hf = cls(specials, template)
    parser = tu._infer_tool_parser(hf)
    module = harmony if parser == "harmony" else atem
    w = tu.TokenizerWrapper(
        hf,
        tool_parser=module.parse_tool_call,
        tool_call_start=module.tool_call_start,
        tool_call_end=module.tool_call_end,
    )
    w._tool_parser_type = parser
    return w


def test_harmony_is_inferred_from_vocab_and_template():
    t = wrapper(HARMONY_SPECIALS, "gpt-oss-20b")
    assert t.think_markers.name == "harmony" and t.tool_parser_type == "harmony"
    assert t.think_start == "<|channel|>" and t.think_end == "<|end|>"
    assert t.think_markers.openers == ("<|channel|>", " to=")
    assert t.think_markers.label_end == "<|message|>"
    assert t.think_markers.calls_via_label and t.tool_call_end == "<|call|>"
    assert t.structural_markers == ("<|start|>assistant", "<|end|>")
    close = t._tokenizer.encode("<|end|><|start|>assistant<|channel|>final<|message|>")
    assert t.think_close_tokens == tuple(close)
    assert t.think_markers.frame == "<|start|>assistant"
    assert t.has_thinking and t.thinking_switch is None
    assert t.reasoning_label_tokens == tuple(t._tokenizer.encode("analysis"))
    assert t.think_label_end_tokens == tuple(t._tokenizer.encode("<|message|>"))


def test_muse_is_inferred_from_vocab_and_template():
    t = wrapper(MUSE_SPECIALS, "muse-glimmer-30b")
    assert t.think_markers.name == "muse" and t.tool_parser_type == "atem"
    assert t.think_start == " to=" and t.think_end == "<|eom|>"
    assert t.think_markers.label_end == "<|message|>" and t.think_markers.openers == (
        " to=",
    )
    assert (
        t.think_markers.calls_via_label and t.tool_call_end == "</atem:function_calls>"
    )
    assert t.has_thinking and t.thinking_switch is None
    assert t.think_markers.frame == "<|start|>assistant"
    close = t._tokenizer.encode("<|eom|><|start|>assistant to=user<|message|>")
    assert t.think_close_tokens == tuple(close)
    # This vocabulary keeps `to=self` in one token: the opener's token form
    # is the whole pair, no label follows (see MergingHF below).
    assert t.think_start_tokens == tuple(t._tokenizer.encode(" to=self"))
    assert t.reasoning_label_tokens == ()


GEMMA_SPECIALS = ("<|channel>", "<channel|>")
NO_SWITCH = "{% for m in messages %}{{ m.content }}{% endfor %}"


@pytest.mark.parametrize(
    "specials, family, thinks",
    [
        (GEMMA_SPECIALS, "channel", False),
        (HARMONY_SPECIALS, "harmony", True),
        (MUSE_SPECIALS, "muse", True),
        (("<think>", "</think>"), "think", False),
    ],
)
def test_only_harmony_and_muse_think_by_their_vocabulary(specials, family, thinks):
    """Behind a template without a switch the markers prove nothing for the
    others."""
    tok = tu.TokenizerWrapper(FakeHF(specials, NO_SWITCH))
    assert tok.think_markers.name == family and tok.thinking_switch is None
    assert tok.has_thinking is thinks


@pytest.mark.parametrize(
    "block, family",
    [(("<think>", "</think>"), "think"), (GEMMA_SPECIALS, "channel")],
)
@pytest.mark.parametrize(
    "frame, markers",
    [
        (HARMONY_SPECIALS, ("<|start|>assistant", "<|end|>")),
        (MUSE_SPECIALS, ("<|start|>assistant", "<|message|>", "<|eom|>")),
    ],
    ids=["harmony", "muse"],
)
def test_structural_markers_are_read_apart_from_the_block(
    block, family, frame, markers
):
    """A vocabulary can hold the block of one family and the frame of another."""
    tok = tu.TokenizerWrapper(FakeHF([*block, *frame], NO_SWITCH))
    assert tok.think_markers.name == family
    assert tok.structural_markers == markers


XTML_SPECIALS = ("<|open|>", "<|close|>", "<|sep|>", "<|end_of_msg|>")


@pytest.mark.parametrize(
    "specials, family",
    [
        (("<think>", "</think>", *GEMMA_SPECIALS), "think"),
        ((*GEMMA_SPECIALS, *XTML_SPECIALS), "channel"),
        ((*XTML_SPECIALS, *HARMONY_SPECIALS), "xtml"),
        ((*XTML_SPECIALS, *MUSE_SPECIALS), "xtml"),
        # Harmony's channel marker without its frame: neither family's.
        ((*MUSE_SPECIALS, "<|channel|>"), None),
    ],
    ids=["think", "channel", "xtml-harmony", "xtml-muse", "none"],
)
def test_a_vocabulary_with_two_kinds_of_markers_has_the_first(specials, family):
    tok = tu.TokenizerWrapper(FakeHF(specials, NO_SWITCH))
    assert tok.think_markers.name == family
    xtml = "<|open|>response<|sep|>" in tok.structural_markers
    assert xtml is (XTML_SPECIALS[0] in specials)


@pytest.mark.parametrize(
    "specials, lacking",
    [(GEMMA_SPECIALS, t) for t in ("<|channel>", "<channel|>")]
    + [
        (HARMONY_SPECIALS, t)
        for t in ("<|start|>", "<|channel|>", "<|message|>", "<|end|>", "<|constrain|>")
    ]
    + [(MUSE_SPECIALS, t) for t in ("<|start|>", "<|message|>", "<|eom|>", "<|eot|>")],
)
def test_a_vocabulary_without_one_of_the_tokens_is_not_the_family_s(specials, lacking):
    assert lacking in specials
    left = [t for t in specials if t != lacking]
    tok = tu.TokenizerWrapper(FakeHF(left, NO_SWITCH))
    assert tok.think_markers.name is None and not tok.has_thinking
    assert tok.structural_markers == ()


def test_muse_s_forced_close_is_what_its_template_writes_there():
    """Between the reasoning and the answer, the answer's recipient included."""
    tok = wrapper(MUSE_SPECIALS, "muse-glimmer-30b")
    answer = {"role": "assistant", "reasoning_content": "PLAN", "content": "BYE"}
    messages = [{"role": "user", "content": "hi"}, answer]
    text = tok._tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=False
    )
    between = text.split("PLAN")[1].split("BYE")[0]
    assert tok.think_markers.forced_close == between
    assert tok.think_close_tokens == tuple(tok._tokenizer.encode(between))


def test_the_recipient_of_muse_s_forced_close_is_not_in_the_answer():
    close = MUSE.think_markers.forced_close
    pieces = [
        " to=",
        "self",
        "<|message|>",
        "plan",
        *_split_specials(close, MUSE_SPECIALS),
        "Bye",
    ]
    content, reasoning, calls, _ = run(ScriptTokenizer(MUSE, pieces), pieces)
    assert (content, reasoning, calls) == ("Bye", "plan", [])


def test_a_channel_closes_the_way_a_plain_pair_does():
    tok = tu.TokenizerWrapper(FakeHF(GEMMA_SPECIALS, NO_SWITCH))
    assert tok.think_close_tokens is None


class MergingHF(FakeHF):
    """A vocabulary that merges the opener's tail into the label, as Muse's
    does (` to=self` is ` to`, `=self`; ` to=` alone is ` to`, `=`)."""

    def encode(self, text, add_special_tokens=False):
        ids = []
        for piece in _split_specials(text, self._specials):
            if piece in self._vocab:
                ids.append(self._vocab[piece])
                continue
            for word in re.findall(r" to(?==)|=\w+|=|\S+|\s+", piece):
                ids.append(self._vocab.setdefault(word, len(self._vocab) + 1))
        return ids


def test_muse_opener_tokens_follow_the_vocabulary():
    """The budget matches tokens: with the label merged into the opener's
    last token, the opener's token form is the pair and no label follows."""
    hf = MergingHF(MUSE_SPECIALS, chat_template("muse-glimmer-30b"))
    assert hf.encode(" to=self") != hf.encode(" to=") + hf.encode("self")
    t = tu.TokenizerWrapper(hf, tool_parser=atem.parse_tool_call,
                            tool_call_start=atem.tool_call_start,
                            tool_call_end=atem.tool_call_end)  # fmt: skip
    assert t.think_start == " to=" and t.think_start_tokens == tuple(
        hf.encode(" to=self")
    )
    assert t.reasoning_label_tokens == ()
    # An answer's recipient is not the reasoning's opener.
    assert (
        t.rfind_think_start(hf.encode("<|start|>assistant to=user<|message|>x")) == -1
    )
    prompt = hf.encode(
        "<|start|>assistant to=self<|message|>x<|eom|><|start|>assistant"
    )
    assert initial_state(t, prompt) == ("frame", "")


# -- the stream ---------------------------------------------------------------


class ScriptTokenizer:
    """A tokenizer whose ids decode to the pieces of a script: the text the
    model would produce, cut where the test wants token boundaries. One id
    per distinct piece (the budget's matcher compares ids, so a marker
    written twice has one), the stop id for `""`, and the family's label,
    label end and frame, so the limits derive for a script without them."""

    has_chat_template = True
    has_thinking = True
    has_tool_calling = True
    structural_markers = ()
    chat_template = ""

    def __init__(self, wrapped, pieces):
        for name in (
            "think_markers",
            "think_start",
            "think_end",
            "tool_call_start",
            "tool_call_end",
            "tool_parser",
            "tool_parser_type",
            "structural_markers",
        ):
            setattr(self, name, getattr(wrapped, name))
        markers = self.think_markers
        label, label_end = markers.reasoning_label or "", markers.label_end or ""
        # The frame as the scripts write it: the marker, then the role.
        frame = re.findall(r"<\|[^|]*\|>|[^<]+", markers.frame or "")
        extras = [w for w in (label, label_end, *frame) if w]
        self._pieces = list(dict.fromkeys([*pieces, "", *extras]))
        self._ids = {w: i for i, w in enumerate(self._pieces)}
        self.eos = self._ids[""]
        self.eos_token_ids = {self.eos}
        self.think_start_tokens = self.encode(self.think_start)
        joined = self.encode(self.think_start + label)
        if joined[: len(self.think_start_tokens)] != self.think_start_tokens:
            self.think_start_tokens = joined  # ` to`, `=self`: as the wrapper has it
        self.think_end_tokens = self.encode(self.think_end)
        self.tool_call_start_tokens = self.encode(self.tool_call_start or "")
        self.tool_call_end_tokens = self.encode(self.tool_call_end or "")
        self.think_label_end_tokens = self.encode(label_end)
        self.reasoning_label_tokens = self.encode(label)
        self.think_close_tokens = self.encode(markers.forced_close or "") or None

    @property
    def detokenizer(self):
        return StubDetokenizer(self._pieces)

    def ids(self, pieces):
        return [self._ids[p] for p in pieces]

    def __len__(self):
        return len(self._pieces)

    def encode(self, text, add_special_tokens=False):
        """`text` tiled with the pieces, longest first; () when it cannot be."""
        by_length = sorted((p for p in self._pieces if p), key=len, reverse=True)
        out = []
        while text:
            piece = next((p for p in by_length if text.startswith(p)), None)
            if piece is None:
                return ()
            out.append(self._ids[piece])
            text = text[len(piece) :]
        return tuple(out)

    def decode(self, ids):
        return "".join(self._pieces[i] for i in ids)

    def _rfind(self, tokens, marker):
        return max((i for i, t in enumerate(tokens) if t == marker[0]), default=-1)

    def rfind_think_start(self, tokens, start=None, end=None):
        return self._rfind(tokens, self.think_start_tokens or (-1,))

    def rfind_think_end(self, tokens, start=None, end=None):
        return self._rfind(tokens, self.think_end_tokens or (-1,))


class EuroScriptTokenizer(ScriptTokenizer):
    """A script read by mlx-lm's BPE detokenizer; its pieces `<E2>`, `<82>`
    and `<AC>` are the bytes of a euro sign."""

    BYTES = {"<E2>": b"\xe2", "<82>": b"\x82", "<AC>": b"\xac"}

    def __init__(self, wrapped, pieces):
        super().__init__(wrapped, pieces)
        self.raw = [self.BYTES.get(p, p.encode()) for p in self._pieces]

    def decode(self, ids):
        return b"".join(self.raw[i] for i in ids).decode(errors="replace")

    def convert_ids_to_tokens(self, ids):
        to_char = {v: k for k, v in tu._byte_decoder().items()}
        return ["".join(to_char[b] for b in self.raw[i]) for i in ids]

    @property
    def detokenizer(self):
        return tu.BPEStreamingDetokenizer(self)


def run(
    tok,
    pieces,
    tools=None,
    tools_enabled=True,
    prompt=(),
    limits=None,
    streaming=False,
    **kw,
):
    asm = TextAssembler(
        tok,
        prompt_tokens=list(prompt),
        tools=tools,
        streaming=streaming,
        tools_enabled=tools_enabled,
        **kw,
    )
    content = reasoning = ""
    calls = []
    # The events as the engine would build them, the stop token (the `""`
    # piece, an eos) appended: it is never text. `limits`: the budget the
    # sequence was emitted under, when the test set one.
    if limits is None:
        limits = limits_for(tok, list(prompt), tools=tools_enabled)
    events = tracked_events(limits, tok.ids(pieces), eos=tok.eos)
    for ev in events:
        d = asm.feed(ev)
        content += d.content
        reasoning += d.reasoning
        calls += d.tool_calls
    return content, reasoning, calls, asm


HARMONY = wrapper(HARMONY_SPECIALS, "gpt-oss-20b")
MUSE = wrapper(MUSE_SPECIALS, "muse-glimmer-30b")
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "The weather in a city.",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}, "days": {"type": "integer"}},
            },
        },
    }
]


def test_harmony_stream_routes_analysis_final_and_tool_calls():
    pieces = [
        "<|channel|>", "analysis", "<|message|>", "The user ", "asks.", "<|end|>",
        "<|start|>", "assistant", "<|channel|>", "final", "<|message|>", "Hello", " there",
    ]  # fmt: skip
    content, reasoning, calls, asm = run(ScriptTokenizer(HARMONY, pieces), pieces)
    assert reasoning == "The user asks." and content == "Hello there" and not calls
    # The channel's label counts (as Gemma's does), the answer's does not.
    assert asm.reasoning_tokens == 5

    pieces = [
        "<|channel|>", "analysis", "<|message|>", "call it", "<|end|>", "<|start|>",
        "assistant", "<|channel|>", "commentary", " to=", "functions.get_weather",
        " ", "<|constrain|>", "json", "<|message|>", '{"city":', ' "Berlin"}', "<|call|>",
    ]  # fmt: skip
    content, reasoning, calls, _ = run(ScriptTokenizer(HARMONY, pieces), pieces, TOOLS)
    assert reasoning == "call it" and content == ""
    assert [c["function"]["name"] for c in calls] == ["get_weather"]
    assert calls[0]["function"]["arguments"] == '{"city": "Berlin"}'

    # The recipient before the channel, as the template renders history.
    pieces = [
        "<|start|>", "assistant", " to=", "functions.get_weather", "<|channel|>",
        "commentary", " json", "<|message|>", '{"city": "Oslo"}', "<|call|>",
    ]  # fmt: skip
    content, reasoning, calls, _ = run(ScriptTokenizer(HARMONY, pieces), pieces, TOOLS)
    assert calls[0]["function"]["arguments"] == '{"city": "Oslo"}' and content == ""

    # A commentary without a recipient is a visible preamble.
    pieces = ["<|channel|>", "commentary", "<|message|>", "Let me look.", "<|end|>"]
    content, reasoning, calls, _ = run(ScriptTokenizer(HARMONY, pieces), pieces, TOOLS)
    assert content == "Let me look." and reasoning == "" and not calls


def test_muse_stream_routes_self_user_and_a_tool_recipient():
    pieces = [
        " to=", "self", "<|message|>", "plan ", "first", "<|eom|>", "<|start|>",
        "assistant", "<|message|>", "Done.",
    ]  # fmt: skip
    tok = ScriptTokenizer(MUSE, pieces)
    content, reasoning, calls, asm = run(
        tok, pieces, prompt=tok.ids(["<|start|>", "assistant"])
    )
    assert reasoning == "plan first" and content == "Done." and not calls
    # The head (`self`, `<|message|>`) and two text tokens: the opener is
    # the frame's and counts nothing, as usage counts.
    assert asm.reasoning_tokens == 4

    block = (
        '<atem:function_calls>\n<atem:invoke name="get_weather">\n'
        '<atem:parameter name="city">Berlin</atem:parameter>\n'
        '<atem:parameter name="days">3</atem:parameter>\n'
        "</atem:invoke>\n</atem:function_calls>"
    )
    pieces = [
        " to=",
        "get_weather",
        "<|message|>",
        block[:20],
        block[20:60],
        block[60:],
    ]
    content, reasoning, calls, _ = run(ScriptTokenizer(MUSE, pieces), pieces, TOOLS)
    assert content == "" and reasoning == ""
    assert calls[0]["function"]["name"] == "get_weather"
    assert calls[0]["function"]["arguments"] == '{"city": "Berlin", "days": 3}'

    # Tools off: the message is the model's text, shown as it is.
    content, _, calls, _ = run(
        ScriptTokenizer(MUSE, pieces), pieces, TOOLS, tools_enabled=False
    )
    assert not calls and content == "".join(pieces)


class JinjaHF(FakeHF):
    """Renders with transformers, which knows the tag `{% generation %}`."""

    def apply_chat_template(
        self, messages, add_generation_prompt=True, tokenize=True, **kw
    ):
        from transformers.utils.chat_template_utils import render_jinja_template

        rendered, _ = render_jinja_template(
            [messages],
            chat_template=self.chat_template,
            add_generation_prompt=add_generation_prompt,
            **kw,
        )
        return self.encode(rendered[0]) if tokenize else rendered[0]


MUSE_1_5 = wrapper(MUSE_SPECIALS, "muse-glimmer-1.5-30b", JinjaHF)

MUSE_CALL = (
    '<atem:function_calls>\n<atem:invoke name="get_weather">\n'
    '<atem:parameter name="city">Oslo</atem:parameter>\n'
    "</atem:invoke>\n</atem:function_calls>"
)
MUSE_NEXT = ["<|eom|>", "<|start|>", "assistant"]
MUSE_NOTE = [" to=", "commentary", "<|message|>", "Let me", " look."]
MUSE_TURN = [
    *(" to=", "self", "<|message|>", "Plan."), *MUSE_NEXT, *MUSE_NOTE, *MUSE_NEXT,
    *(" to=", "get_weather", "<|message|>", MUSE_CALL), *MUSE_NEXT,
    *(" to=", "commentary", "<|message|>", " And again."), *MUSE_NEXT,
    *(" to=", "get_weather", "<|message|>", MUSE_CALL),
]  # fmt: skip


def written_turn(tok, turn, **kw):
    """The prompt, and the assistant turn `turn` as the model's own template
    writes it behind that prompt."""
    render = tok._tokenizer.apply_chat_template
    user = {"role": "user", "content": "hi"}
    prompt = render([user], tokenize=False, **kw)
    whole = render([user, turn], tokenize=False, add_generation_prompt=False, **kw)
    assert whole.startswith(prompt)
    return prompt, whole[len(prompt) :]


def test_a_message_to_each_recipient_muse_may_name_goes_where_the_name_says():
    """The recipients are the template's own list for the model."""
    answer = {"role": "assistant", "content": "x"}
    prompt, _ = written_turn(MUSE_1_5, answer, tools=TOOLS)
    (listed,) = re.findall(r"# Valid recipients: (.*)\.<\|eot\|>", prompt)
    names = re.findall(r'"([^"]+)"', listed)
    assert names == ["self", "commentary", "[func_name] (e.g., get_weather)", "user"]
    routes = {n: route_label(MUSE, n) for n in ("self", "commentary", "user")}
    assert routes == {"self": "reasoning", "commentary": "normal", "user": "normal"}
    assert route_label(MUSE, "get_weather") == "tool"


def test_a_turn_with_a_note_comes_back_as_its_template_wrote_it():
    turn = {
        "role": "assistant",
        "reasoning_content": "Plan.",
        "content": "Let me look.",
        "tool_calls": [
            {"function": {"name": "get_weather", "arguments": {"city": "Oslo"}}}
        ],
    }
    _, written = written_turn(MUSE_1_5, turn, tools=TOOLS)
    pieces = _split_specials(written.removesuffix("<|eot|>"), MUSE_SPECIALS)
    assert " to=commentary" in pieces[3 + 2]
    content, reasoning, calls, _ = run(
        ScriptTokenizer(MUSE, [*pieces, *FRAME]), pieces, TOOLS
    )
    assert (content, reasoning) == ("Let me look.", "Plan.")
    assert [c["function"] for c in calls] == [
        {"name": "get_weather", "arguments": '{"city": "Oslo"}'}
    ]


@pytest.mark.parametrize("api", ["chat", "messages", "responses"])
def test_notes_beside_calls_are_text_on_every_api(api):
    """Muse writes a note to the user before or between its calls."""
    tok = ScriptTokenizer(MUSE, MUSE_TURN)
    user = [{"role": "user", "content": "hi"}]
    function = TOOLS[0]["function"]
    if api == "chat":
        req = chat.parse_chat_request({"messages": user, "tools": TOOLS}, "m")
        responder = chat.ChatResponder
    elif api == "messages":
        tool = {"name": function["name"], "input_schema": function["parameters"]}
        body = {"max_tokens": 99, "messages": user, "tools": [tool]}
        req = messages.parse_messages_request(body, "m")
        responder = messages.MessagesResponder
    else:
        body = {"input": "hi", "tools": [{"type": "function", **function}]}
        req = responses.parse_responses_request(body, "m")
        responder = responses.ResponsesResponder

    def events():
        return tracked_events(None, tok.ids(MUSE_TURN), eos=tok.eos)

    out = responder(tok, req, tok.ids(FRAME)).complete(events(), 0)
    chunks = list(responder(tok, req, tok.ids(FRAME)).stream(events(), 0))
    if api == "chat":
        choice = out["choices"][0]
        said = choice["message"]
        assert said["content"] == "Let me look. And again."
        assert said["reasoning"] == "Plan." and len(said["tool_calls"]) == 2
        assert choice["finish_reason"] == "tool_calls"
        deltas = [c["choices"][0]["delta"] for c in chunks]
        streamed = [d["content"] for d in deltas if d.get("content")]
        assert streamed == ["Let me", " look.", " And again."]
    elif api == "messages":
        blocks = [b.get("text", b["type"]) for b in out["content"]]
        want = ["thinking", "Let me look.", "tool_use", " And again.", "tool_use"]
        assert blocks == want and out["stop_reason"] == "tool_use"
        kinds = [c["delta"] for c in chunks if c["type"] == "content_block_delta"]
        streamed = [d["text"] for d in kinds if d["type"] == "text_delta"]
        assert streamed == ["Let me", " look.", " And again."]
    else:
        kinds = [i["type"] for i in out["output"]]
        assert kinds == ["reasoning", *["message", "function_call"] * 2]
        said = [
            i["content"][0]["text"] for i in out["output"] if i["type"] == "message"
        ]
        assert said == ["Let me look.", " And again."]
        streamed = [c["delta"] for c in chunks if c["type"].endswith("text.delta")]
        assert streamed == ["Plan.", "Let me", " look.", " And again."]


@pytest.mark.parametrize("tools", [True, False], ids=["tools", "plain"])
def test_notes_and_the_answer_of_muse_are_the_content(tools):
    pieces = [
        *MUSE_NOTE, *MUSE_NEXT, *MUSE_NOTE[:3], " One moment.", *MUSE_NEXT,
        *(" to=", "user", "<|message|>", " Sunny."),
    ]  # fmt: skip
    tok = ScriptTokenizer(MUSE, pieces)
    content, reasoning, calls, shown = fed(tok, pieces, FRAME, tools_enabled=tools)
    assert (content, reasoning, calls) == (
        "Let me look. One moment. Sunny.",
        "",
        [],
    )
    said = {"Let me", " look.", " One moment.", " Sunny."}
    assert shown == [p in said for p in pieces]


@pytest.mark.parametrize("way", ["unrouted", "raw"])
def test_a_note_goes_out_as_written_where_the_client_gets_the_blocks_as_written(way):
    """As a message to the user does; the raw endpoint keeps every marker."""
    pieces = [*MUSE_NOTE, "<|eom|>"]
    tok = ScriptTokenizer(MUSE, pieces)
    content, reasoning, calls, shown = fed(tok, pieces, FRAME, **WAYS[way])
    kept = len(pieces) - (way == "unrouted")
    assert (content, reasoning, calls) == ("".join(pieces[:kept]), "", [])
    assert shown == [i < kept for i in range(len(pieces))]


def named(surface, name):
    """One tool of that name, as the API declares it."""
    schema = {"type": "object", "properties": {}}
    if surface == "messages":
        return {"tools": [{"name": name, "input_schema": schema}]}
    tool = {"name": name, "description": "d", "parameters": schema}
    if surface == "chat":
        return {"tools": [{"type": "function", "function": tool}]}
    return {"tools": [{"type": "function", **tool}]}


@pytest.mark.parametrize("surface", ["chat", "messages", "responses"])
@pytest.mark.parametrize(
    "tok, name, is_taken",
    [
        (MUSE_1_5, "commentary", True),
        # The model writes a name as the router reads it: without the blanks.
        (MUSE_1_5, "commentary ", True),
        (MUSE_1_5, "\tuser", True),
        (MUSE_1_5, "", True),
        (MUSE_1_5, "user", True),
        (MUSE_1_5, "self", True),
        (MUSE_1_5, "commentary.post", False),
        (MUSE_1_5, "assistant", False),
        (MUSE, "self", True),
        (MUSE, "user", True),
        # Its template names no such recipient.
        (MUSE, "commentary", False),
        # A tool's recipient has a namespace of its own there.
        (HARMONY, "commentary", False),
        (HARMONY, "user", False),
    ],
)
def test_a_tool_cannot_have_the_name_of_another_recipient(tok, name, is_taken, surface):
    """The model could never call it."""
    if not is_taken:
        assert _generation(tok, surface, named(surface, name)).tokens
        return
    with pytest.raises(ApiError) as e:
        _generation(tok, surface, named(surface, name))
    assert e.value.status == 400 and e.value.param == "tools"
    if name or surface != "messages":  # which asks for a name itself
        assert repr(name) in str(e.value) and "another name" in str(e.value)


@pytest.mark.parametrize("is_written", [True, False], ids=["written", "comment"])
def test_the_taken_names_are_those_the_chosen_template_writes(tmp_path, is_written):
    """Not one a comment has, nor one of the template for chats without tools."""
    hf = tu.load(muse_checkpoint(tmp_path))._tokenizer
    theirs = chat_template("muse-glimmer-30b")
    hf.chat_template = '{#- no "commentary" here -#}' + theirs
    if is_written:
        listed = "{{- 'Recipients: \"commentary\".' -}}" + theirs
        hf.chat_template = {"default": theirs, "tool_use": listed}
    tok = tu.TokenizerWrapper(
        hf,
        tool_parser=atem.parse_tool_call,
        tool_call_start=atem.tool_call_start,
        tool_call_end=atem.tool_call_end,
    )
    tools = named("chat", "commentary")
    if not is_written:
        assert _generation(tok, "chat", tools).tokens
        return
    with pytest.raises(ApiError, match="'commentary'"):
        _generation(tok, "chat", tools)


@pytest.mark.parametrize("name", ["commentary", "assistant"])
def test_a_tool_the_template_leaves_the_name_to_is_called(name):
    call = MUSE_CALL.replace("get_weather", name)
    pieces = [" to=", name, "<|message|>", call]
    tools = named("chat", name)["tools"]
    content, _, calls, _ = run(ScriptTokenizer(MUSE, pieces), pieces, tools)
    assert content == "" and [c["function"]["name"] for c in calls] == [name]


@pytest.mark.parametrize(
    "written, finish, stops",
    [
        ([" to=", "commentary"], "length", None),
        ([" to=", "comm"], "length", None),
        ([" to=", "commentary", "<|eom|>"], None, None),
        ([" to=", "commentary", "<|message|>"], None, ["ssage|>"]),
    ],
    ids=["limit", "limit in the name", "end of the message", "stop string"],
)
def test_the_cut_head_of_a_call_to_a_tool_of_that_name_is_text(written, finish, stops):
    """As the head of every other call."""
    tok = ScriptTokenizer(MUSE, written)
    tools = named("chat", "commentary")["tools"]
    asm = TextAssembler(
        tok, prompt_tokens=tok.ids(FRAME), tools=tools, stop_words=stops
    )
    ids = tok.ids(written)
    ends = [*[None] * (len(ids) - 1), finish]
    events = [TokenEvent(t, -0.1, end) for t, end in zip(ids, ends, strict=True)]
    text = "".join(asm.feed(e).content for e in events)
    assert text == "".join(written).removesuffix("ssage|>" if stops else "")
    assert all(shown for _, shown in asm.pending_events)


CUT_HEADS = {
    "frame": (MUSE, [" to=", "user", "<|message|>", "One.", "<|eom|>", "<|start|>"]),
    "opener": (MUSE, [*(" to=", "user", "<|message|>", "One."), *MUSE_NEXT, " to"]),
    "first opener": (MUSE, [" to"]),
    "harmony frame": (
        HARMONY,
        ["<|channel|>", "final", "<|message|>", "One.", "<|end|>", "<|start|>"],
    ),
    "harmony opener": (
        HARMONY,
        [
            *("<|channel|>", "final", "<|message|>", "One.", "<|end|>"),
            *("<|start|>", "assistant", " to"),
        ],
    ),
}


@pytest.mark.parametrize("cut", CUT_HEADS)
def test_the_start_of_a_head_the_limit_cut_is_no_text(cut):
    family, pieces = CUT_HEADS[cut]
    tok = ScriptTokenizer(family, pieces)
    content, reasoning, calls, shown = fed(tok, pieces, FRAME, "length")
    said = "One." if "One." in pieces else ""
    assert (content, reasoning, calls) == (said, "", [])
    assert shown == [p == "One." for p in pieces]
    # The raw endpoint gives what the model wrote.
    raw, *_ = fed(tok, pieces, FRAME, "length", **WAYS["raw"])
    assert raw == "".join(pieces)
    # Where the client gets the heads as written, it gets the start of one.
    unrouted, *_ = fed(tok, pieces, FRAME, "length", **WAYS["unrouted"])
    assert unrouted.endswith(" to") is cut.endswith("opener")
    assert "<|start|>" not in unrouted


@pytest.mark.parametrize(
    "end, stops",
    [
        (["<|start|>", "<", "|"], None),
        (["<|start|>", " so"], None),
        (["<|message|>"], ["<|message|>HALT"]),
    ],
    ids=["text behind a stray marker", "a stray marker", "start of a stop string"],
)
def test_text_that_starts_no_marker_of_the_family_is_kept_at_the_limit(end, stops):
    pieces = ["<|channel|>", "final", "<|message|>", "One.", *end]
    tok = ScriptTokenizer(HARMONY, pieces)
    content, *_ = fed(tok, pieces, FRAME, "length", stop_words=stops)
    assert content == "One." + "".join(end)


@pytest.mark.parametrize(
    "end",
    [[" to"], ["<", "|"], ["<", "|", "start", "|", ">"], [" <|sta"]],
    ids="".join,
)
@pytest.mark.parametrize(
    "family, head",
    [
        (MUSE, [" to=", "user", "<|message|>"]),
        (MUSE, ["<|message|>"]),
        (MUSE, []),
        (HARMONY, ["<|channel|>", "final", "<|message|>"]),
        (HARMONY, []),
    ],
    ids=["muse", "muse-no-name", "muse-frame", "harmony", "harmony-frame"],
)
def test_an_answer_that_ends_like_the_start_of_a_marker_keeps_its_end(
    family, head, end
):
    """Ordinary tokens wrote it behind the answer's text."""
    pieces = [*head, "I go", *end]
    tok = ScriptTokenizer(family, pieces)
    content, _, _, shown = fed(tok, pieces, FRAME, "length")
    assert content == "I go" + "".join(end)
    assert shown == [i >= len(head) for i in range(len(pieces))]


def test_a_stop_string_ends_a_note_as_it_ends_the_answer():
    pieces = [*MUSE_NOTE, *MUSE_NEXT]
    tok = ScriptTokenizer(MUSE, pieces)
    asm = TextAssembler(tok, prompt_tokens=tok.ids(FRAME), stop_words=["look"])
    evs = tracked_events(None, tok.ids(pieces), eos=tok.eos)
    assert "".join(asm.feed(e).content for e in evs) == "Let me "
    assert asm.stopped and asm.stopped_word == "look"


def steps_over(tok, limits, pieces, prompt):
    """The budget driven as the generator drives it over a script: the
    wishes are `pieces`, the context starts with `prompt`."""
    tracker = ThinkingBudget(limits)
    steps = Steps(tracker, tok.ids(pieces), prompt=prompt)
    steps.run(len(pieces))
    return tracker, steps


def test_a_prompt_in_an_answer_head_opens_no_block():
    """A prompt that ends inside the head of the answer's label (Harmony's
    `<|channel|>final` before `<|message|>`): the budget starts in that
    head, as the assembler does, and judges it at its end - the answer is
    no reasoning, nothing counts, nothing is forced."""
    script = ["<|channel|>", "final", "<|message|>", "Hi", " there", ",", " friend"]
    tok = ScriptTokenizer(HARMONY, [*script, "Hello", "<|end|>"])
    prompt = tok.ids(["<|channel|>", "final"])
    assert limits_for(tok, prompt) is not None
    assert initial_state(tok, prompt) == ("label", "<|channel|>final")
    content, reasoning, _, asm = run(
        tok, ["<|message|>", "Hello", "<|end|>"], prompt=prompt
    )
    assert content == "Hello" and reasoning == ""
    assert asm.reasoning_tokens == 0
    wishes = [*script[2:], "<|end|>"]
    limits = replace(limits_for(tok, prompt), max_tokens=4)
    tracker, steps = steps_over(tok, limits, wishes, prompt)
    assert steps.out == tok.ids(wishes)
    assert tracker.reasoning_tokens == 0 and not tracker.thinking_truncated
    assert not any(steps.forced)


def test_the_limits_carry_the_head_the_prompt_holds():
    tok = ScriptTokenizer(
        HARMONY, ["<|channel|>", "final", "analysis", "<|message|>", "<|end|>"]
    )
    limits = limits_for(tok, tok.ids(["<|channel|>", "final"]))
    assert limits.head == tuple(tok.ids(["final"])) and limits.seeded
    # The opener alone: an empty head, still to be written.
    limits = limits_for(tok, tok.ids(["<|channel|>"]))
    assert limits.head == () and limits.seeded
    # A head the prompt completed is no head any more: the block is open.
    limits = limits_for(tok, tok.ids(["<|channel|>", "analysis", "<|message|>"]))
    assert limits.head is None and limits.seeded
    # A channel whose label the budget does not read starts in the block.
    limits = limits_for(ChannelStubTokenizer(), [6, 1, 7, CHANNEL_OPEN, LABEL])
    assert limits.head is None and limits.seeded


def test_a_prompt_in_a_tool_head_opens_no_block():
    """The prompt ends in `<|channel|>commentary`, the model adds the
    recipient: a tool call, as the assembler routes it - no reasoning,
    and no close forced into the call's head under a small budget."""
    pieces = [
        "<|channel|>", "commentary", " to=", "functions.get_weather", "<|message|>",
        '{"city": "Kiel"}', "<|call|>", "final", "<|end|>",
    ]  # fmt: skip
    tok = ScriptTokenizer(HARMONY, pieces)
    prompt = tok.ids(pieces[:2])
    assert limits_for(tok, prompt) is not None
    content, reasoning, calls, asm = run(tok, pieces[2:7], TOOLS, prompt=prompt)
    assert [c["function"]["name"] for c in calls] == ["get_weather"]
    assert content == "" and reasoning == ""
    assert asm.reasoning_tokens == 0
    limits = replace(limits_for(tok, prompt), max_tokens=2)
    tracker, steps = steps_over(tok, limits, pieces[2:7], prompt)
    assert steps.out == tok.ids(pieces[2:7])
    assert tracker.reasoning_tokens == 0 and not any(steps.forced)


REASONING_HEAD = [
    "<|channel|>", "analysis", "<|message|>", "thought", "<|end|>", "final", "Bye", "x",
]  # fmt: skip
# What the forced close looks like after the head's end: the end marker,
# the next message's frame, the answer's channel.
HARMONY_CLOSE = [
    "<|end|>", "<|start|>", "assistant", "<|channel|>", "final", "<|message|>",
]  # fmt: skip


def test_a_prompt_in_a_reasoning_head_at_budget_zero_is_closed_at_once():
    """The head could not be masked (the prompt wrote it): at its end the
    close follows at once. Without room even for the head's end nothing
    counts and nothing is shown; a budget of one holds it, and counts it."""
    tok = ScriptTokenizer(HARMONY, REASONING_HEAD)
    prompt = tok.ids(["<|channel|>", "analysis"])
    assert limits_for(tok, prompt) is not None
    wishes = ["<|message|>", "thought", *["x"] * 5, "Bye"]
    emitted = ["<|message|>", *HARMONY_CLOSE, "Bye"]
    limits = replace(limits_for(tok, prompt), max_tokens=0)
    tracker, steps = steps_over(tok, limits, wishes, prompt)
    assert steps.out == tok.ids(emitted)
    assert tracker.reasoning_tokens == 0 and not tracker.thinking_truncated
    assert steps.suppressed[0] and steps.forced == [False] + [True] * 6 + [False]
    content, reasoning, _, asm = run(tok, emitted, prompt=prompt, limits=limits)
    assert content == "Bye" and reasoning == ""
    assert asm.reasoning_tokens == 0 and not asm.thinking_truncated

    limits = replace(limits, max_tokens=1)
    tracker, steps = steps_over(tok, limits, wishes, prompt)
    assert steps.out == tok.ids(emitted)
    assert tracker.reasoning_tokens == 1 and tracker.thinking_truncated
    assert not any(steps.suppressed)


@pytest.mark.parametrize("stop", ["start", "|>assist"])
@pytest.mark.parametrize("family", ["harmony", "muse"])
def test_a_stop_string_in_the_close_of_a_suppressed_block_shows_none_of_it(
    family, stop
):
    """The stop string ends the output in the frame the close writes: what of
    it comes before the stop string is the budget's, not the answer's."""
    if family == "harmony":
        prompt, wrapped = ["<|channel|>", "analysis"], HARMONY
        pieces = ["<|message|>", *HARMONY_CLOSE]
    else:
        prompt, wrapped = ["<|start|>", "assistant"], MUSE
        pieces = [" to=", "self", "<|message|>", "<|eom|>", "<|start|>", "assistant"]
    tok = ScriptTokenizer(wrapped, [*prompt, *pieces, "user", "<|message|>"])
    limits = replace(limits_for(tok, tok.ids(prompt)), max_tokens=0)
    evs = tracked_events(limits, tok.ids(pieces), finish=None)
    assert evs[pieces.index("assistant")].suppressed
    asm = TextAssembler(tok, prompt_tokens=tok.ids(prompt), stop_words=[stop])
    deltas = [asm.feed(e) for e in evs]
    assert asm.stopped and not any(d.content or d.reasoning for d in deltas)
    assert not any(shown for _, shown in asm.pending_events)


def test_a_prompt_in_a_reasoning_head_counts_as_before():
    tok = ScriptTokenizer(HARMONY, REASONING_HEAD)
    prompt = tok.ids(["<|channel|>", "analysis"])
    content, reasoning, _, asm = run(
        tok, ["<|message|>", "thought", "<|end|>"], prompt=prompt
    )
    assert reasoning == "thought" and content == ""
    # The head's end and the thought; the prompt's part is paid for.
    assert asm.reasoning_tokens == 2
    # With a budget the close lands where it did: head end, thought, one
    # more, the free token, then the close.
    wishes = ["<|message|>", "thought", *["x"] * 8, "Bye"]
    limits = replace(limits_for(tok, prompt), max_tokens=4)
    tracker, steps = steps_over(tok, limits, wishes, prompt)
    emitted = ["<|message|>", "thought", "x", "x", *HARMONY_CLOSE, "Bye"]
    assert steps.out == tok.ids(emitted)
    assert tracker.reasoning_tokens == 4 and tracker.thinking_truncated


def test_a_prompt_in_an_answer_head_keeps_the_opener_gate():
    """The gate that keeps a block out stands from the first token on, also
    for a prompt that ends inside the answer's head: a reasoning channel
    the model opens later has no room and is masked."""
    script = [
        "<|message|>", "Hi", "<|end|>", "<|start|>", "assistant", "<|channel|>",
        "analysis", "<|message|>", "thought", "thought", "thought", "Bye",
    ]  # fmt: skip
    tok = ScriptTokenizer(HARMONY, ["final", *script])
    prompt = tok.ids(["<|channel|>", "final"])
    for budget in (0, 2):
        limits = replace(limits_for(tok, prompt), max_tokens=budget)
        tracker, steps = steps_over(tok, limits, script, prompt)
        assert tok.ids(["analysis"])[0] not in steps.out
        assert tracker.reasoning_tokens == 0 and not any(steps.forced)


def test_a_block_after_a_prompt_in_a_reasoning_head_pays_its_own_head():
    """What the prompt wrote of a head is paid for once: the head of the
    next block counts whole."""
    tok = ScriptTokenizer(HARMONY, REASONING_HEAD)
    prompt = tok.ids(["<|channel|>", "analysis"])
    block = ["<|message|>", "thought", "<|end|>"]
    pieces = [*block, "<|start|>", "assistant", "<|channel|>", "analysis", *block]
    content, reasoning, _, asm = run(tok, pieces, prompt=prompt)
    assert reasoning == "thoughtthought" and content == ""
    # The head's end and the thought; then opener, label, its end, the thought.
    assert asm.reasoning_tokens == 6


def test_a_label_end_the_prompt_began_is_finished_by_the_model():
    """A label end of several tokens whose first the prompt holds: the
    head ends with the token that completes it."""
    tok = ScriptTokenizer(HARMONY, [*REASONING_HEAD, "~"])
    limits = limits_for(tok, tok.ids(["<|channel|>", "analysis"]))
    message, rest = tok.ids(["<|message|>", "~"])
    limits = replace(limits, label_end=(message, rest), head=(*limits.head, message))
    tracker = ThinkingBudget(limits)
    for t in tok.ids(["~", "thought"]):
        tracker.observe(t, None)
    # The label end's own token and the thought.
    assert tracker.in_reasoning and tracker.reasoning_tokens == 2


HEAD_TEMPLATE = (
    "{% for m in messages %}<|start|>{{ m.role }}<|message|>{{ m.content }}<|end|>"
    "{% endfor %}{% if add_generation_prompt %}<|start|>assistant<|channel|>HEAD"
    "{% endif %}"
)


def test_a_prompt_in_an_answer_head_is_not_refused_at_budget_zero():
    """No room to think and a prompt inside a head: only a head that means
    reasoning leaves a block to close, and only that is refused when the
    close does not fit."""

    def served(head, max_tokens=4):
        template = "{{ tools and tools | length }}" + HEAD_TEMPLATE
        hf = FakeHF(HARMONY_SPECIALS, template.replace("HEAD", head))
        tok = tu.TokenizerWrapper(
            hf,
            tool_parser=harmony.parse_tool_call,
            tool_call_start=harmony.tool_call_start,
            tool_call_end=harmony.tool_call_end,
        )
        body = {
            "messages": [{"role": "user", "content": "hi"}],
            "tools": TOOLS,
            "max_tokens": max_tokens,
            "max_reasoning_tokens": 0,
        }
        req = chat.parse_chat_request(body, "m")
        try:
            return hf, chat.to_generation_request(tok, req)
        except ApiError as e:
            return hf, e

    hf, gen = served("final")
    assert not isinstance(gen, ApiError), gen
    assert gen.reasoning.head == tuple(hf.encode("final"))
    assert gen.reasoning.seeded and gen.reasoning.max_tokens == 0
    _, refused = served("analysis")
    assert isinstance(refused, ApiError)
    assert "opens a think block" in str(refused)
    # Closing a head costs its end and the close, seven tokens: a request
    # that leaves the answer none is refused, one more is served.
    _, refused = served("analysis", max_tokens=7)
    assert isinstance(refused, ApiError) and "takes 7 tokens" in str(refused)
    _, gen = served("analysis", max_tokens=8)
    assert not isinstance(gen, ApiError), gen


def test_a_prompt_in_a_muse_answer_recipient_opens_no_block():
    """A prompt that ends in the recipient's opener (` to=`): the head is
    all the model's. `user` is the answer - no block, nothing forced under
    a budget of one; `self` reasons and counts as at the frame."""
    pieces = [
        "<|start|>", "assistant", " to=", "user", "<|message|>", "Done.", "<|eom|>",
        "self", "plan",
    ]  # fmt: skip
    tok = ScriptTokenizer(MUSE, pieces)
    prompt = tok.ids(pieces[:3])
    assert limits_for(tok, prompt) is not None
    assert initial_state(tok, prompt) == ("label", " to=")
    answer = ["user", "<|message|>", "Done.", "<|eom|>"]
    content, reasoning, _, asm = run(tok, answer, prompt=prompt)
    assert content == "Done." and reasoning == ""
    assert asm.reasoning_tokens == 0
    limits = replace(limits_for(tok, prompt), max_tokens=1)
    tracker, steps = steps_over(tok, limits, answer, prompt)
    assert steps.out == tok.ids(answer) and not any(steps.forced)
    assert tracker.reasoning_tokens == 0
    # The head (`self`, `<|message|>`) and `plan`.
    content, reasoning, _, asm = run(
        tok, ["self", "<|message|>", "plan", "<|eom|>"], prompt=prompt
    )
    assert reasoning == "plan" and asm.reasoning_tokens == 3


HELD = [
    "Hi <", "<|channel|>", "analysis", "<|message|>", "thought", "<|end|>", "<|start|>",
    "assistant", "<|channel|>", "final", "<|message|>", "Bye",
]  # fmt: skip


def test_text_held_before_the_opener_stays_the_answers():
    """A `<` before the opener is held back as its possible start and
    released with it: the answer's text, not the label's - `analysis`
    stays `analysis`, the block is reasoning, as the budget counted it."""
    tok = ScriptTokenizer(HARMONY, HELD)
    assert limits_for(tok, []) is not None
    content, reasoning, _, asm = run(tok, HELD)
    assert content == "Hi <Bye" and reasoning == "thought"
    # The opener, `analysis`, `<|message|>` and the thought.
    assert asm.reasoning_tokens == 4


@pytest.mark.parametrize(
    "family, frame, pieces, answer",
    [
        (HARMONY, [], ["Hi", "<"] + HELD[1:], ("Hi<Bye", "thought")),
        (HARMONY, [], ["Hi", "<"], ("Hi<", "")),
        (HARMONY, [], ["Hi", "<", "html>"], ("Hi<html>", "")),
        (MUSE, ["<|start|>", "assistant"], ["<", "<|message|>", "Bye"], ("<Bye", "")),
        (MUSE, ["<|start|>", "assistant"], ["<"], ("<", "")),
        (MUSE, ["<|start|>", "assistant"], ["<", "html>"], ("<html>", "")),
    ],
    ids=[
        "released by the opener",
        "released at the end",
        "released by text",
        "Muse, released by a marker",
        "Muse, released at the end",
        "Muse, released by text",
    ],
)
def test_a_token_held_at_the_frame_keeps_its_log_probabilities(
    family, frame, pieces, answer
):
    """A token whose whole text is held at the frame gets its verdict when
    the opener, a marker, text or the end of the stream releases that text
    into the content."""
    tok = ScriptTokenizer(family, pieces)
    prompt = tok.ids(frame)
    assert initial_state(tok, prompt)[0] == "frame"
    content, reasoning, _, asm = run(tok, pieces, prompt=prompt)
    assert (content, reasoning) == answer
    # Muse leaves the frame after text, so its held token comes first.
    text = pieces[: pieces.index("<") + 1]
    shown = [(e.token, s) for e, s in asm.pending_events[: len(text)]]
    assert shown == [(t, True) for t in tok.ids(text)]


def test_text_held_before_the_opener_stays_in_order_without_routing():
    tok = ScriptTokenizer(HARMONY, HELD)
    content, reasoning, _, _ = run(tok, HELD, route_thinking=False)
    assert reasoning == ""
    assert content == (
        "Hi <<|channel|>analysis<|message|>thought<|end|>"
        "<|channel|>final<|message|>Bye"
    )


def test_harmony_text_at_the_frame_keeps_its_log_probabilities():
    """Text Harmony writes at the frame, before any channel, goes to the
    content; the log probabilities of its tokens go with it."""
    pieces = ["Hi", " there", "<|channel|>", "final", "<|message|>", "Bye"]
    tok = ScriptTokenizer(HARMONY, pieces)
    prompt = tok.ids(["<|start|>", "assistant"])
    assert initial_state(tok, prompt)[0] == "frame"
    content, reasoning, calls, asm = run(tok, pieces, prompt=prompt)
    assert content == "Hi thereBye" and reasoning == "" and not calls
    shown = [(e.token, s) for e, s in asm.pending_events]
    assert shown[:2] == [(t, True) for t in tok.ids(["Hi", " there"])]


CALL_LABEL = [
    "commentary", " to=", "functions.get_weather", " ", "<|constrain|>", "json",
    "<|message|>", '{"city": "Oslo"}', "<|call|>",
]  # fmt: skip


@pytest.mark.parametrize("route", [True, False], ids=["routed", "unrouted"])
@pytest.mark.parametrize("finish", ["call", "length"])
@pytest.mark.parametrize(
    "family, frame, head, end",
    [
        (HARMONY, ["<|start|>", "assistant"], ["<|channel|>", *CALL_LABEL[:-2]], "<|call|>"),
        (
            MUSE,
            ["<|start|>", "assistant"],
            [" to=", "send", "<|message|>", "<atem:function_calls>"],
            "</atem:function_calls>",
        ),
    ],
    ids=["harmony", "muse"],
)  # fmt: skip
def test_logprobs_list_a_call_the_label_opened_that_goes_back_as_text(
    family, frame, head, end, finish, route
):
    """The label names a tool, and the parser refuses the call: its opener,
    label and text go back into the content, and their tokens with them."""
    pieces = [*head, "no", " call"] + ([end] if finish == "call" else [])
    tok = ScriptTokenizer(family, pieces)
    prompt = tok.ids(frame)
    asm = TextAssembler(tok, prompt_tokens=prompt, tools=TOOLS, route_thinking=route)
    ids = tok.ids(pieces)
    evs = [TokenEvent(t, -0.1) for t in ids]
    evs[-1] = TokenEvent(ids[-1], -0.1, "length" if finish == "length" else None)
    deltas = [asm.feed(e) for e in evs]
    assert "".join(d.content for d in deltas) == "".join(pieces)
    assert not [c for d in deltas for c in d.tool_calls]
    assert asm.pending_events == [(e, True) for e in evs]


FRAME = ["<|start|>", "assistant"]
CHANNEL_FIRST = ["<|channel|>", *CALL_LABEL[:-2]]
RECIPIENT_FIRST = [
    " to=", "functions.get_weather", "<|channel|>", "commentary", " json",
    "<|message|>",
]  # fmt: skip
MUSE_HEAD = [" to=", "get_weather", "<|message|>"]
ATEM_CALL = (
    '<atem:invoke name="get_weather">\n<atem:parameter name="city">Oslo'
    "</atem:parameter>\n</atem:invoke>\n"
)
WAYS = {
    "routed": {},
    "unrouted": {"route_thinking": False},
    "raw": {"route_thinking": False, "tools_enabled": False, "lead": False, "raw": True},
}  # fmt: skip


def fed(tok, pieces, prompt, finish=None, **kw):
    """Content, reasoning, calls and the verdicts of a scripted stream."""
    asm = TextAssembler(tok, prompt_tokens=tok.ids(prompt), tools=TOOLS, **kw)
    ids = tok.ids(pieces)
    evs = [TokenEvent(t, -0.1) for t in ids]
    evs[-1] = TokenEvent(ids[-1], -0.1, finish)
    deltas = [asm.feed(e) for e in evs]
    assert [e for e, _ in asm.pending_events] == evs
    return (
        "".join(d.content for d in deltas),
        "".join(d.reasoning for d in deltas),
        [c["function"]["name"] for d in deltas for c in d.tool_calls],
        [shown for _, shown in asm.pending_events],
    )


def _cut(head):
    """A call's head up to a name that makes it a call."""
    return head[:2] if head[0] == " to=" else head[:3]


CALL_HEADS = pytest.mark.parametrize(
    "family, head, good, bad, end",
    [
        (HARMONY, CHANNEL_FIRST, '{"city": "Oslo"}', '{"city": no', "<|call|>"),
        (HARMONY, RECIPIENT_FIRST, '{"city": "Oslo"}', '{"city": no', "<|call|>"),
        (
            MUSE,
            [*MUSE_HEAD, "<atem:function_calls>\n"],
            ATEM_CALL,
            "no call",
            "</atem:function_calls>",
        ),
    ],
    ids=["channel-first", "recipient-first", "muse"],
)


@pytest.mark.parametrize("way", WAYS)
@CALL_HEADS
def test_a_call_that_goes_out_as_one_is_not_in_the_content(
    family, head, good, bad, end, way
):
    """On the raw endpoint no call goes out: the text is what was written."""
    pieces = [*head, good, end]
    tok = ScriptTokenizer(family, pieces)
    content, reasoning, calls, shown = fed(tok, pieces, FRAME, **WAYS[way])
    assert reasoning == ""
    if way == "raw":
        assert (content, calls) == ("".join(pieces), []) and all(shown)
    else:
        assert (content, calls) == ("", ["get_weather"]) and not any(shown)


@pytest.mark.parametrize("way", WAYS)
@pytest.mark.parametrize("fate", ["refused", "cut-in-the-text", "cut-in-the-head"])
@CALL_HEADS
def test_a_call_that_does_not_go_out_is_the_text_the_model_wrote(
    family, head, good, bad, end, fate, way
):
    """Refused by the parser or cut off by the length: its opener, head and
    text are the content, each token with its log probability."""
    pieces = {
        "refused": [*head, bad, end],
        "cut-in-the-text": [*head, bad],
        "cut-in-the-head": _cut(head),
    }[fate]
    tok = ScriptTokenizer(family, pieces)
    finish = None if fate == "refused" else "length"
    content, reasoning, calls, shown = fed(tok, pieces, FRAME, finish, **WAYS[way])
    assert (content, reasoning, calls) == ("".join(pieces), "", [])
    assert all(shown)


@pytest.mark.parametrize("way", WAYS)
@pytest.mark.parametrize("stop", ["eos", "word"])
@pytest.mark.parametrize("place", ["head", "text"])
@CALL_HEADS
def test_a_call_a_stop_ends_is_the_text_the_model_wrote(
    family, head, good, bad, end, place, stop, way
):
    """The stop token or the stop string itself is no text of the model."""
    written = [*head, bad] if place == "text" else _cut(head)
    pieces = [*written, "" if stop == "eos" else "HALT"]
    tok = ScriptTokenizer(family, pieces)
    words = {"stop_words": ["HALT"]} if stop == "word" else {}
    finish = "stop" if stop == "eos" else None
    content, reasoning, calls, shown = fed(
        tok, pieces, FRAME, finish, **WAYS[way], **words
    )
    assert (content, reasoning, calls) == ("".join(pieces[:-1]), "", [])
    assert shown == [True] * (len(pieces) - 1) + [False]


@pytest.mark.parametrize("way", WAYS)
@CALL_HEADS
def test_a_call_to_a_tool_that_is_not_on_offer_is_the_text_the_model_wrote(
    family, head, good, bad, end, way
):
    pieces = [p.replace("get_weather", "get_time") for p in (*head, good, end)]
    tok = ScriptTokenizer(family, pieces)
    content, reasoning, calls, shown = fed(tok, pieces, FRAME, **WAYS[way])
    assert (content, reasoning, calls) == ("".join(pieces), "", [])
    assert all(shown)


@pytest.mark.parametrize("way", WAYS)
@pytest.mark.parametrize(
    "head",
    [
        " to=~browser.search~<|channel|>~commentary~ ~functions.get_weather",
        " to=~browser.search~<|channel|>~commentary~ to=~functions.get_weather",
        " to=~browser.search~ to=~functions.get_weather~<|channel|>~commentary",
        " to=~browser.search~ to=~functions.get_weather",
        "<|channel|>~commentary~ to=~browser.search~ ~functions.get_weather",
        "<|channel|>~functions.get_weather~ to=",
        "<|channel|>~functions.get_weather",
        "<|channel|>~functions.get_weather~ ~<|constrain|>~json",
    ],
)
def test_a_tool_the_head_names_in_another_place_is_not_called(head, way):
    """The recipient is what stands behind the first `to=`."""
    pieces = [*head.split("~"), *CALL_LABEL[-3:]]
    tok = ScriptTokenizer(HARMONY, pieces)
    content, reasoning, calls, shown = fed(tok, pieces, FRAME, **WAYS[way])
    assert (content, reasoning, calls) == ("".join(pieces), "", [])
    assert all(shown)


@pytest.mark.parametrize("route", [True, False], ids=["routed", "unrouted"])
@CALL_HEADS
def test_a_call_without_tools_on_offer_is_the_text_the_model_wrote(
    family, head, good, bad, end, route
):
    pieces = [*head, good, end]
    tok = ScriptTokenizer(family, pieces)
    content, reasoning, calls, shown = fed(
        tok, pieces, FRAME, route_thinking=route, tools_enabled=False
    )
    assert (content, reasoning, calls) == ("".join(pieces), "", [])
    assert all(shown)


@pytest.mark.parametrize("route", [True, False], ids=["routed", "unrouted"])
@CALL_HEADS
def test_a_head_cut_without_tools_on_offer_is_the_text_the_model_wrote(
    family, head, good, bad, end, route
):
    pieces = head[:2] if head[0] == " to=" else head[:4]
    tok = ScriptTokenizer(family, pieces)
    kw = {"route_thinking": route, "tools_enabled": False}
    content, reasoning, calls, shown = fed(tok, pieces, FRAME, "length", **kw)
    assert (content, reasoning, calls) == ("".join(pieces), "", []) and all(shown)


@pytest.mark.parametrize("way", WAYS)
def test_a_refused_call_begins_where_the_prompt_ended(way):
    """The prompt wrote the channel opener: the model's text begins behind
    it. A chat client that gets the block as written sees the opener."""
    pieces = [*CALL_LABEL[:-2], '{"city": no', "<|call|>"]
    tok = ScriptTokenizer(HARMONY, ["<|channel|>", *pieces])
    content, _, calls, shown = fed(tok, pieces, [*FRAME, "<|channel|>"], **WAYS[way])
    opener = "<|channel|>" if way == "unrouted" else ""
    assert (content, calls) == (opener + "".join(pieces), [])
    assert all(shown)


def test_a_refused_call_shows_the_label_the_prompt_began_once():
    head, pieces = CHANNEL_FIRST[:2], [*CHANNEL_FIRST[2:], '{"city": no', "<|call|>"]
    tok = ScriptTokenizer(HARMONY, [*head, *pieces])
    content, _, calls, shown = fed(tok, pieces, FRAME + head, **WAYS["unrouted"])
    assert (content, calls) == ("".join([*head, *pieces]), [])
    assert all(shown)


@pytest.mark.parametrize("way", WAYS)
@pytest.mark.parametrize(
    "recipient, channel, is_text",
    [
        ("browser.search", "commentary", False),
        ("browser.search", "analysis", False),
        ("browser.search", "final", True),
        ("user", "final", True),
        ("browser.search", " final", True),
        ("user", "commentary", True),
        ("assistant", "commentary", True),
    ],
)
def test_a_recipient_first_names_a_call_as_behind_the_channel(
    recipient, channel, is_text, way
):
    """A recipient that is no declared function: its message is a call the
    parser refuses, in either place of the recipient. The final channel and
    a message to the user are the answer's."""
    pieces = [" to=", recipient, "<|channel|>", channel, "<|message|>", "q"]
    tok = ScriptTokenizer(HARMONY, pieces)
    content, reasoning, calls, shown = fed(tok, pieces, FRAME, "length", **WAYS[way])
    if is_text and way == "routed":
        assert content == "q" and shown == [False] * 5 + [True]
    else:
        assert content == "".join(pieces) and all(shown)
    assert reasoning == "" and not calls


@pytest.mark.parametrize("way", WAYS)
@pytest.mark.parametrize("recipient", ["browser.search", "se", "self"])
def test_a_recipient_cut_before_its_channel_names_a_call(recipient, way):
    """Only Muse has the reasoning behind `self`."""
    pieces = [" to=", recipient]
    tok = ScriptTokenizer(HARMONY, pieces)
    content, reasoning, calls, shown = fed(tok, pieces, FRAME, "length", **WAYS[way])
    assert (content, reasoning, calls) == (" to=" + recipient, "", [])
    assert all(shown)


@pytest.mark.parametrize("recipient", ["se", "self", "use", "comm", "commentary"])
def test_a_recipient_of_muse_cut_where_it_could_be_a_reader_is_no_text(recipient):
    pieces = [" to=", recipient]
    tok = ScriptTokenizer(MUSE, pieces)
    content, reasoning, calls, shown = fed(tok, pieces, FRAME, "length")
    assert (content, reasoning, calls) == ("", "", []) and not any(shown)


@pytest.mark.parametrize(
    "family, recipient, marker, is_call",
    [
        (MUSE, "self", "<|message|>", False),
        (MUSE, "user", "<|message|>", False),
        (MUSE, "commentary", "<|message|>", False),
        (MUSE, "get_weather", "<|message|>", True),
        (MUSE, "use", "<|message|>", True),
        (HARMONY, "assistant", "<|channel|>", False),
        (HARMONY, "assist", "<|channel|>", True),
        (HARMONY, "functions.get_weather", "<|channel|>", True),
    ],
)
@pytest.mark.parametrize("size", [1, 4, -2], ids=["one", "four", "all-but-two"])
def test_a_recipient_is_read_without_the_marker_a_stop_string_cuts(
    family, recipient, marker, is_call, size
):
    """The stop string ends the output inside the marker behind the name:
    what is left of the marker is no part of it, and the name is whole."""
    pieces = [" to=", recipient, marker]
    tok = ScriptTokenizer(family, pieces)
    left, stop = marker[:size], marker[size:]
    content, reasoning, calls, shown = fed(tok, pieces, FRAME, stop_words=[stop])
    written = " to=" + recipient + left if is_call else ""
    assert (content, reasoning, calls) == (written, "", [])
    assert shown == [is_call] * 3


@pytest.mark.parametrize(
    "family, recipient, marker, is_call",
    [
        (MUSE, "user", "<|eom|>", False),
        (MUSE, "use", "<|eom|>", True),
        (HARMONY, "assistant", "<|end|>", False),
        (HARMONY, "assist", "<|end|>", True),
    ],
)
@pytest.mark.parametrize("size", [1, 3], ids=["one", "three"])
def test_a_recipient_is_read_without_the_end_marker_a_stop_string_cuts(
    family, recipient, marker, is_call, size
):
    """The message ends in its head, the output in the end marker."""
    pieces = [" to=", recipient, marker]
    tok = ScriptTokenizer(family, pieces)
    left, stop = marker[:size], marker[size:-1]
    content, reasoning, calls, shown = fed(tok, pieces, FRAME, stop_words=[stop])
    written = " to=" + recipient + left if is_call else ""
    assert (content, reasoning, calls) == (written, "", [])
    assert shown == [is_call] * 3


@pytest.mark.parametrize(
    "family, reader, marker, stop",
    [
        (MUSE, "user", "<|message|>", "r<|me"),
        (HARMONY, "assistant", "<|channel|>", "t<|ch"),
    ],
)
def test_a_stop_string_that_begins_in_a_reader_s_name_shows_none_of_it(
    family, reader, marker, stop
):
    pieces = [" to=", reader, marker]
    tok = ScriptTokenizer(family, pieces)
    content, reasoning, calls, shown = fed(tok, pieces, FRAME, stop_words=[stop])
    assert (content, reasoning, calls) == ("", "", []) and not any(shown)


def test_an_opener_begun_again_in_the_name_is_text_at_the_length_limit():
    """No stop string cut a marker here: the name is what the model wrote."""
    pieces = [" to=", " to"]
    tok = ScriptTokenizer(MUSE, pieces)
    content, reasoning, calls, shown = fed(tok, pieces, FRAME, "length")
    assert (content, reasoning, calls) == (" to= to", "", []) and all(shown)


@pytest.mark.parametrize("reader", ["user", "assistant"])
@pytest.mark.parametrize("channel", ["analysis", " analysis"])
def test_a_message_to_a_reader_on_the_analysis_channel_is_reasoning(reader, channel):
    pieces = [" to=", reader, "<|channel|>", channel, "<|message|>", "hm", "<|end|>"]
    tok = ScriptTokenizer(HARMONY, pieces)
    assert fed(tok, pieces, FRAME)[:3] == ("", "hm", [])


@pytest.mark.parametrize("recipient", ["users", "assistant2"])
def test_a_recipient_that_only_begins_like_a_reader_is_a_call(recipient):
    pieces = ["<|channel|>", "commentary", " to=", recipient, "<|message|>", "{}"]
    pieces += ["<|call|>"]
    tok = ScriptTokenizer(HARMONY, pieces)
    content, reasoning, calls, shown = fed(tok, pieces, FRAME)
    assert (content, reasoning, calls) == ("".join(pieces), "", []) and all(shown)


@pytest.mark.parametrize("channel", ["analysis", "commentary"])
@pytest.mark.parametrize(
    "recipient, is_call",
    [("us", False), ("assist", False), ("user", False), ("get", True), ("", True)],
)
def test_a_recipient_cut_behind_the_channel_that_could_be_a_reader_is_no_text(
    recipient, is_call, channel
):
    """The message could yet be reasoning or answer; without a letter of the
    name it is taken for a call's."""
    pieces = ["<|channel|>", channel, " to=", *([recipient] if recipient else [])]
    tok = ScriptTokenizer(HARMONY, pieces)
    content, reasoning, calls, shown = fed(tok, pieces, FRAME, "length")
    assert (content, reasoning) == ("".join(pieces) if is_call else "", "")
    assert not calls and shown == [is_call] * len(pieces)


@pytest.mark.parametrize("reader", ["user", "assistant"])
@pytest.mark.parametrize("tail", [[], [" code"], [" ", "<|constrain|>", "json"]])
@pytest.mark.parametrize(
    "channel, content, reasoning",
    [("analysis", "", "hm"), ("commentary", "hm", ""), ("final", "hm", "")],
)
def test_a_reader_behind_the_channel_leaves_the_message_to_the_channel(
    channel, content, reasoning, tail, reader
):
    pieces = ["<|channel|>", channel, " to=", reader, *tail, "<|message|>", "hm"]
    pieces += ["<|end|>"]
    tok = ScriptTokenizer(HARMONY, pieces)
    assert fed(tok, pieces, FRAME)[:3] == (content, reasoning, [])


def test_a_label_shown_as_it_comes_is_listed_as_it_comes():
    """Routing off and no tools on offer: nothing waits for the label's end,
    each token's log probability goes out with its text."""
    tok = ScriptTokenizer(HARMONY, CHANNEL_FIRST)
    asm = TextAssembler(
        tok, prompt_tokens=tok.ids(FRAME), route_thinking=False, tools_enabled=False
    )
    evs = [TokenEvent(t, -0.1) for t in tok.ids(CHANNEL_FIRST)]
    for i, (event, piece) in enumerate(zip(evs, CHANNEL_FIRST, strict=True)):
        assert asm.feed(event).content == piece
        assert asm.pending_events == [(e, True) for e in evs[: i + 1]]


@pytest.mark.parametrize("way", WAYS)
@pytest.mark.parametrize(
    "opener", [[" to="], [" to", "="], [" ", "to="], ["to="], ["au", "to="], ["auto="]]
)
def test_an_opener_at_the_start_of_the_stream_is_as_the_model_wrote_it(opener, way):
    """The detokenizer drops the space a stream starts with: ` to=` and `to=`
    arrive as the same text. A token that is that space alone is not listed."""
    pieces = [*opener, *RECIPIENT_FIRST[1:], '{"city": no', "<|call|>"]
    tok = EuroScriptTokenizer(HARMONY, pieces)
    content, _, calls, shown = fed(tok, pieces, FRAME, **WAYS[way])
    assert (content, calls) == ("".join(pieces), [])
    assert shown == [opener != [" ", "to="]] + [True] * (len(pieces) - 1)


@pytest.mark.parametrize("way", WAYS)
@pytest.mark.parametrize("first", [["<|channel|>", "final"], [" to=", "user"]])
def test_an_opener_without_its_space_stays_so_in_a_later_message(first, way):
    """Only the start of the stream drops a space, whatever it began with."""
    call = ["to=", *RECIPIENT_FIRST[1:], '{"city": no', "<|call|>"]
    pieces = [*first, "<|message|>", "x", "<|end|>", *FRAME, *call]
    tok = EuroScriptTokenizer(HARMONY, pieces)
    content, _, calls, shown = fed(tok, pieces, FRAME, **WAYS[way])
    written = {
        "routed": ["x", *call],
        "unrouted": [*first, "<|message|>", "x", *call],
        "raw": pieces,
    }[way]
    assert (content, calls) == ("".join(written), [])
    assert [p for p, listed in zip(pieces, shown, strict=True) if listed] == written


@pytest.mark.parametrize(
    "family, label",
    [
        (HARMONY, ["<|channel|>", "comm"]),
        (HARMONY, [" to="]),
        (HARMONY, [" to=", "us"]),
        (HARMONY, [" to=", "assistant"]),
        (MUSE, [" to=", "se"]),
        (MUSE, [" to=", "user"]),
    ],
)
def test_a_cut_head_that_names_no_call_stays_out_of_the_content(family, label):
    """It may have become the reasoning's or the answer's head."""
    tok = ScriptTokenizer(family, label)
    content, reasoning, calls, shown = fed(tok, label, FRAME, "length")
    assert (content, reasoning, calls) == ("", "", []) and not any(shown)


@pytest.mark.parametrize("route", [True, False], ids=["routed", "unrouted"])
def test_a_call_the_message_ends_in_its_head_is_the_text_the_model_wrote(route):
    pieces = [*CHANNEL_FIRST[:4], "<|end|>", *FRAME, "<|channel|>", "final"]
    pieces += ["<|message|>", "Bye"]
    tok = ScriptTokenizer(HARMONY, pieces)
    content, reasoning, calls, shown = fed(tok, pieces, FRAME, route_thinking=route)
    answer = "Bye" if route else "<|channel|>final<|message|>Bye"
    assert content == "".join(pieces[:5]) + answer
    assert reasoning == "" and not calls
    assert shown == [True] * 5 + [False] * 2 + [not route] * 3 + [True]


@pytest.mark.parametrize("way", ["routed", "unrouted"])
@pytest.mark.parametrize(
    "family, recipient, end",
    [
        (HARMONY, "assist", "<|end|>"),
        (HARMONY, "us", "<|end|>"),
        (MUSE, "use", "<|eom|>"),
        (MUSE, "se", "<|eom|>"),
        (HARMONY, "user", "<|end|>"),
        (MUSE, "self", "<|eom|>"),
    ],
)
def test_the_end_of_the_message_ends_the_recipient(family, recipient, end, way):
    """A name that only begins like a reader's is a tool's once it is whole."""
    pieces = [" to=", recipient, end]
    tok = ScriptTokenizer(family, pieces)
    content, reasoning, calls, shown = fed(tok, pieces, FRAME, **WAYS[way])
    is_reader = way == "routed" and recipient in ("user", "self")
    assert content == ("" if is_reader else "".join(pieces))
    assert (reasoning, calls) == ("", []) and shown == [not is_reader] * 3


@pytest.mark.parametrize("way", WAYS)
@pytest.mark.parametrize("is_good", [True, False], ids=["whole", "refused"])
@CALL_HEADS
def test_the_end_of_the_message_ends_the_call_in_it(
    family, head, good, bad, end, is_good, way
):
    """The model ended the call's message without the end of a call: the call
    is judged there, and the next messages go where they belong."""
    first, last = [*head, good if is_good else bad], ["<|message|>", "Bye"]
    if family is HARMONY:
        block = ["<|channel|>", "analysis", "<|message|>", "hm", "<|end|>", *FRAME]
        first, rest = [*first, "<|end|>"], [*FRAME, *block, "<|channel|>", "final"]
    else:
        block = [" to=", "self", "<|message|>", "hm", "<|eom|>", *FRAME]
        first, rest = [*first, "<|eom|>"], [*FRAME, *block, " to=", "user"]
    pieces = [*first, *rest, *last]
    tok = ScriptTokenizer(family, pieces)
    content, reasoning, calls, shown = fed(tok, pieces, FRAME, **WAYS[way])
    if way == "raw":
        assert content == "".join(pieces) and not calls
        return
    called = "" if is_good else "".join(first)
    assert calls == (["get_weather"] if is_good else [])
    assert shown[: len(first)] == [not is_good] * len(first)
    assert content.startswith(called) and content.endswith("Bye")
    if way == "routed":
        assert (content, reasoning) == (called + "Bye", "hm")


@pytest.mark.parametrize("way", ["routed", "unrouted"])
@pytest.mark.parametrize("stops", [None, ["|> Oslo~"]], ids=["free", "held"])
@pytest.mark.parametrize(
    "family, head, marker, end",
    [
        (HARMONY, CHANNEL_FIRST, "<|end|>", "<|call|>"),
        (HARMONY, RECIPIENT_FIRST, "<|end|>", "<|call|>"),
        (HARMONY, CHANNEL_FIRST, "<|call|>", "<|call|>"),
        (HARMONY, CHANNEL_FIRST, "<|end|>", "<|end|>"),
        (MUSE, MUSE_HEAD, "<|eom|>", "</atem:function_calls>"),
    ],
)
def test_a_marker_that_ordinary_tokens_write_in_an_argument_is_text(
    family, head, marker, end, stops, way
):
    """Only the control token ends the call: its text can stand in a value."""
    value = ["<|", marker[2:-2], "|> <", marker[1:] + marker + " Oslo"]
    if family is HARMONY:
        body = ['{"city": "', *value, '"}']
    else:
        before, _, after = ATEM_CALL.partition("Oslo")
        body = ["<atem:function_calls>\n" + before, *value, after]
    pieces = [*head, *body, end]
    tok = ScriptTokenizer(family, [*pieces, marker])
    content, reasoning, calls, asm = run(
        tok, pieces, TOOLS, prompt=tok.ids(FRAME), stop_words=stops, **WAYS[way]
    )
    assert [json.loads(c["function"]["arguments"]) for c in calls] == [
        {"city": f"{marker} {marker}{marker} Oslo"}
    ]
    assert content == reasoning == ""
    assert not any(shown for _, shown in asm.pending_events)


def test_a_stop_string_behind_a_marker_s_text_in_one_token_leaves_the_call_whole():
    pieces = [*CHANNEL_FIRST, '{"city": "', "<|", "call", '|> Oslo"}HALT']
    tok = ScriptTokenizer(HARMONY, [*pieces, "<|call|>"])
    content, _, calls, asm = run(
        tok, pieces, TOOLS, prompt=tok.ids(FRAME), stop_words=["HALT"]
    )
    assert asm.stopped and content == ""
    assert [json.loads(c["function"]["arguments"]) for c in calls] == [
        {"city": "<|call|> Oslo"}
    ]


@pytest.mark.parametrize("recipient", ["se", "us", "use"])
def test_a_recipient_cut_behind_the_prompt_s_opener_is_no_text(recipient):
    """Muse: `self` or `user` could yet stand there."""
    tok = ScriptTokenizer(MUSE, [" to=", recipient])
    out = fed(tok, [recipient], [*FRAME, " to="], "length")
    assert out == ("", "", [], [False])


@pytest.mark.parametrize("marker", ["<|end|>", "<|call|>"])
def test_a_stop_string_that_is_an_end_marker_stops_at_its_text_too(marker):
    """The client's stop string counts as text, whichever tokens write it."""
    body = ['{"city": "', "<|", marker[2:-2], "|>", ' Oslo"}']
    pieces = [*CHANNEL_FIRST, *body]
    tok = ScriptTokenizer(HARMONY, [*pieces, marker])
    asm = TextAssembler(
        tok, prompt_tokens=tok.ids(FRAME), tools=TOOLS, stop_words=[marker]
    )
    deltas = [asm.feed(TokenEvent(t, -0.1)) for t in tok.ids(pieces)]
    assert asm.stopped and asm.stopped_word == marker
    written = "".join(CHANNEL_FIRST) + '{"city": "'
    assert "".join(d.content for d in deltas) == written


def test_a_refused_call_of_another_namespace_ends_with_its_message():
    pieces = [" to=", "browser.search", "<|channel|>", "analysis", "<|message|>"]
    pieces += ["{}", "<|end|>", *FRAME, "<|channel|>", "analysis", "<|message|>", "hm"]
    tok = ScriptTokenizer(HARMONY, pieces)
    content, reasoning, calls, _ = fed(tok, pieces, FRAME, "length")
    assert (content, reasoning, calls) == ("".join(pieces[:7]), "hm", [])


class MarkedScriptTokenizer(ScriptTokenizer):
    """Harmony's control tokens as markers: with a stop string the text is
    matched as written, part by part."""

    @property
    def marker_tokens(self):
        return {self._ids[p]: p for p in self._pieces if p in HARMONY_SPECIALS}


@pytest.mark.parametrize("route", [False, True], ids=["inline", "routed"])
@pytest.mark.parametrize(
    "stop",
    [["n <|end|>X", "X"], ["<|end|>X", "X"], ["d|>X", "X"], ["X"]],
    ids=["before", "whole", "inside", "after"],
)
def test_a_stop_string_in_an_end_marker_cuts_it_as_with_a_stand_in(stop, route):
    """A stop string that begins in the block's end marker or before it: the
    text before it is the same whether the marker came as text in the token
    of the stop or as a control token with a stand-in."""
    head = ["<|start|>", "assistant", "<|channel|>", "analysis", "<|message|>"]
    out = []
    for cls, model in (
        (ScriptTokenizer, ["plan ", "<|end|>X"]),
        (MarkedScriptTokenizer, ["plan ", "<|end|>", "X"]),
    ):
        tok = cls(HARMONY, [*head, *model, "<|end|>"])
        content, reasoning, _, asm = run(
            tok, model, prompt=tok.ids(head), route_thinking=route, stop_words=stop
        )
        out.append((content, reasoning, asm.stopped_word))
    assert out[0] == out[1]


@pytest.mark.parametrize("streaming", [False, True], ids=["whole", "streamed"])
@pytest.mark.parametrize("cls", [ScriptTokenizer, MarkedScriptTokenizer])
# "jsonq" holds the label's last part as the possible start of the stop.
@pytest.mark.parametrize("stop", [None, ["zzz"], ["jsonq"]])
@pytest.mark.parametrize("lead", [True, False], ids=["prompt-opened", "model-opened"])
def test_a_label_in_parts_that_turns_out_a_call_is_not_shown_without_routing(
    lead, stop, cls, streaming
):
    """Reasoning not routed apart: a label that comes in several tokens and
    names a recipient is the call's header, parsed and not shown - nor is
    the opener before it, the prompt's or the model's; the log
    probabilities of its tokens stay out of the content too."""
    head = ["<|start|>", "assistant"] + (["<|channel|>"] if lead else [])
    model = CALL_LABEL if lead else ["<|channel|>", *CALL_LABEL]
    tok = cls(HARMONY, [*head, *model, "<|end|>"])
    content, reasoning, calls, asm = run(
        tok,
        model,
        TOOLS,
        prompt=tok.ids(head),
        route_thinking=False,
        stop_words=stop,
        streaming=streaming,
    )
    assert [c["function"]["name"] for c in calls] == ["get_weather"]
    assert content == "" and reasoning == ""
    assert not any(shown for _, shown in asm.pending_events)


@pytest.mark.parametrize(
    "opener",
    [[" to=", "get_weather"], [" to", "=get_weather"], [" to", "=", "get_weather"]],
    ids=["opener-whole", "opener-split", "opener-in-three"],
)
@pytest.mark.parametrize("streaming", [False, True], ids=["whole", "streamed"])
def test_a_muse_recipient_in_parts_is_hidden_only_when_it_names_a_tool(
    streaming, opener
):
    """Routing off, Muse's recipient over two tokens or more, the opener
    itself split as the vocabulary writes it: one that names a tool is the
    call's header, parsed and not shown, and its tokens' log probabilities
    stay out of the content; `self` goes out as written."""
    block = (
        '<atem:function_calls>\n<atem:invoke name="get_weather">\n'
        '<atem:parameter name="city">Kiel</atem:parameter>\n'
        "</atem:invoke>\n</atem:function_calls>"
    )
    head = ["<|start|>", "assistant"]
    call = [*opener, "<|message|>", block[:30], block[30:]]
    tok = ScriptTokenizer(MUSE, [*head, *call])
    content, reasoning, calls, asm = run(
        tok,
        call,
        TOOLS,
        prompt=tok.ids(head),
        route_thinking=False,
        streaming=streaming,
    )
    assert content == "" and reasoning == ""
    assert calls[0]["function"]["arguments"] == '{"city": "Kiel"}'
    assert not any(shown for _, shown in asm.pending_events)
    plan = [" to=", "self", "<|message|>", "plan ", "first", "<|eom|>"]
    answer = ["<|start|>", "assistant", "<|message|>", "Done."]
    tok = ScriptTokenizer(MUSE, [*head, *plan, *answer])
    content, _, calls, _ = run(
        tok,
        [*plan, *answer],
        TOOLS,
        prompt=tok.ids(head),
        route_thinking=False,
        streaming=streaming,
    )
    assert content == " to=self<|message|>plan first<|eom|>Done." and not calls


def test_a_label_in_parts_its_end_marker_closes_is_shown_as_written_without_routing():
    """Routing off, a label in parts that its end marker closes, no message
    behind it, goes out before the marker, as the model wrote it."""
    head = ["<|start|>", "assistant"]
    model = [
        "<|channel|>", "ana", "lysis", "<|end|>", "<|start|>", "assistant",
        "<|channel|>", "final", "<|message|>", "Done", "<|return|>",
    ]  # fmt: skip
    tok = ScriptTokenizer(HARMONY, [*head, *model])
    prompt = tok.ids(head)
    asm = TextAssembler(tok, prompt_tokens=prompt, tools=TOOLS, route_thinking=False)
    evs = tracked_events(
        limits_for(tok, prompt, tools=True), tok.ids(model), eos=tok.eos, finish=None
    )
    deltas = [asm.feed(e) for e in evs]
    assert "".join(d.content for d in deltas) == (
        "<|channel|>analysis<|end|><|channel|>final<|message|>Done<|return|>"
    )
    assert not [c for d in deltas for c in d.tool_calls]


@pytest.mark.parametrize("cut", ["length", "stop"])
def test_a_label_the_stream_ends_in_is_shown_as_written_without_routing(cut):
    """Routing off, a label the stream ends in before its end - at the
    length limit or a stop string - goes out as the model wrote it, and the
    log probabilities of its tokens with it."""
    head = ["<|start|>", "assistant"]
    model = ["<|channel|>", *CALL_LABEL[:3]]
    tok = ScriptTokenizer(HARMONY, [*head, *model, "<|end|>"])
    prompt = tok.ids(head)
    asm = TextAssembler(
        tok,
        prompt_tokens=prompt,
        tools=TOOLS,
        route_thinking=False,
        stop_words=["functions"] if cut == "stop" else None,
    )
    evs = tracked_events(
        limits_for(tok, prompt, tools=True), tok.ids(model), eos=tok.eos
    )
    if cut == "length":
        # The limit ends the stream on the label's last token, no stop token.
        evs = [*evs[:-2], replace(evs[-2], finish_reason="length")]
    deltas = [asm.feed(e) for e in evs]
    written = "<|channel|>commentary to=" + (
        "functions.get_weather" if cut == "length" else ""
    )
    assert "".join(d.content for d in deltas) == written
    assert not [c for d in deltas for c in d.tool_calls]
    # The stop string's token is booked too; none of its text came out.
    assert [shown for _, shown in asm.pending_events] == (
        [True] * 4 if cut == "length" else [True, True, True, False]
    )


@pytest.mark.parametrize(
    "family, prompt, pieces, shown",
    [
        (MUSE, [" to="], ["self", "<|eom|>X"], [False, True]),
        (HARMONY, ["<|channel|>"], ["<|message|>X"], [True]),
        (MUSE, [], [" to", "=user<|message|>X"], [False, True]),
    ],
    ids=["ended-by-the-message", "ended-at-once", "opened-and-ended"],
)
def test_a_label_s_tokens_are_booked_in_the_step_that_ends_it(
    family, prompt, pieces, shown
):
    """With the first text of the answer in the same token."""
    frame = ["<|start|>", "assistant", *prompt]
    tok = ScriptTokenizer(family, [*frame, *pieces])
    asm = TextAssembler(tok, prompt_tokens=tok.ids(frame), tools=TOOLS)
    evs = [TokenEvent(t, -0.1) for t in tok.ids(pieces)]
    assert "".join(asm.feed(e).content for e in evs) == "X"
    assert asm.pending_events == list(zip(evs, shown, strict=True))


@pytest.mark.parametrize(
    "family, pieces",
    [
        (HARMONY, ["<|channel|>final<|message|>hiSTOP"]),
        (HARMONY, ["<|channel|>", "final<|message|>hiSTOP"]),
        (MUSE, [" to=user<|message|>hiSTOP"]),
        (MUSE, [" to=", "user<|message|>hiSTOP"]),
    ],
    ids=["harmony-whole", "harmony", "muse-whole", "muse"],
)
def test_text_between_an_answer_s_label_and_a_stop_string_is_the_answer_s(
    family, pieces
):
    """Label, text and stop string in one token: the text is no reasoning."""
    frame = ["<|start|>", "assistant"]
    tok = ScriptTokenizer(family, [*frame, *pieces])
    asm = TextAssembler(tok, prompt_tokens=tok.ids(frame), stop_words=["STOP"])
    evs = [TokenEvent(t, -0.1) for t in tok.ids(pieces)]
    deltas = [asm.feed(e) for e in evs]
    assert "".join(d.content for d in deltas) == "hi"
    assert "".join(d.reasoning for d in deltas) == ""
    assert [shown for _, shown in asm.pending_events][-1] is True


@pytest.mark.parametrize("opener", [[" to="], [" to", "="], [" to", "=get_time"]])
@pytest.mark.parametrize("is_later", [False, True], ids=["first", "later"])
@pytest.mark.parametrize("cls", [ScriptTokenizer, EuroScriptTokenizer])
def test_a_refused_call_keeps_an_opener_of_several_tokens(cls, is_later, opener):
    """Muse's vocabulary writes ` to=` as two tokens, the name in the second;
    mlx-lm's BPE detokenizer drops the space when a stream starts with it."""
    name = [] if opener[-1].endswith("time") else ["get_time"]
    frame = ["<|start|>", "assistant"]
    later = ["Hi", "<|eom|>", *frame] if is_later else []
    pieces = [
        *later,
        *opener,
        *name,
        "<|message|>",
        "no call",
        "</atem:function_calls>",
    ]
    tok = cls(MUSE, [*frame, *pieces])
    asm = TextAssembler(tok, prompt_tokens=tok.ids(frame), tools=TOOLS)
    evs = [TokenEvent(t, -0.1) for t in tok.ids(pieces)]
    content = "".join(asm.feed(e).content for e in evs)
    assert content == "Hi" * bool(later) + "".join(pieces[len(later) :])
    shown = [asm.pending_events[i][1] for i in range(len(later), len(evs))]
    assert all(shown)


@pytest.mark.parametrize(
    "head", [[" to=", "functions.nope"], ["commentary", " to=", "functions.nope"]]
)
@pytest.mark.parametrize("route", [True, False], ids=["routed", "unrouted"])
def test_a_refused_call_behind_the_prompt_s_opener_is_as_the_model_wrote_it(
    route, head
):
    """Not routed, the client gets the opener the prompt wrote too."""
    frame = ["<|start|>", "assistant", "<|channel|>"]
    pieces = [*head, "<|message|>", "{}", "<|call|>"]
    tok = ScriptTokenizer(HARMONY, [*frame, *pieces])
    asm = TextAssembler(
        tok, prompt_tokens=tok.ids(frame), tools=TOOLS, route_thinking=route
    )
    evs = [TokenEvent(t, -0.1) for t in tok.ids(pieces)]
    lead = "" if route else "<|channel|>"
    assert "".join(asm.feed(e).content for e in evs) == lead + "".join(pieces)
    assert asm.pending_events == [(e, True) for e in evs]


def test_a_suppressed_opener_behind_held_text_is_no_content():
    """The block is hidden, the text before its opener is the answer's."""
    frame, pieces = ["<|start|>", "assistant"], ["<", " to=self", "<|message|>", "X"]
    tok = ScriptTokenizer(MUSE, [*frame, *pieces])
    asm = TextAssembler(tok, prompt_tokens=tok.ids(frame), tools=TOOLS)
    evs = [
        TokenEvent(t, -0.1, suppressed=i == 1) for i, t in enumerate(tok.ids(pieces))
    ]
    assert "".join(asm.feed(e).content for e in evs) == "<X"
    assert asm.pending_events[:2] == [(evs[0], True), (evs[1], False)]


def test_text_held_before_a_recipient_keeps_the_call():
    """Harmony's recipient before the channel, a `<` held before it: the
    recipient is read after the opener, the call is a call."""
    pieces = [
        "<", " to=", "functions.get_weather", "<|channel|>", "commentary", " json",
        "<|message|>", '{"city": "Oslo"}', "<|call|>",
    ]  # fmt: skip
    tok = ScriptTokenizer(HARMONY, [*pieces, "<|end|>"])
    assert limits_for(tok, []) is not None
    content, reasoning, calls, asm = run(tok, pieces, TOOLS)
    assert [c["function"]["name"] for c in calls] == ["get_weather"]
    assert calls[0]["function"]["arguments"] == '{"city": "Oslo"}'
    assert content == "<" and reasoning == "" and asm.reasoning_tokens == 0


@pytest.mark.parametrize("text", ["<", "Hi"])
def test_text_at_the_frame_makes_the_recipient_the_answers(text):
    """Muse's ` to=` is the opener right after the frame only. Text between
    the two - held back before the opener or written out before it - shuts
    that window for the budget; the assembler reads it the same way: the
    recipient is the answer's text, nothing is reasoning."""
    pieces = [
        text, " to=", "self", "<|message|>", "plan", "<|eom|>", "<|start|>",
        "assistant", "<|message|>", "Done.",
    ]  # fmt: skip
    tok = ScriptTokenizer(MUSE, pieces)
    prompt = tok.ids(["<|start|>", "assistant"])
    assert limits_for(tok, prompt) is not None
    content, reasoning, calls, asm = run(tok, pieces, prompt=prompt)
    assert content == text + " to=selfplanDone."
    assert reasoning == "" and not calls
    assert asm.reasoning_tokens == 0
    # The text, the opener and the recipient are in the content, and so
    # are the log probabilities of their tokens.
    assert [shown for _, shown in asm.pending_events[:3]] == [True] * 3


def test_muse_limits_carry_the_frame_and_the_head():
    """A vocabulary that merges the opener's tail into the label (Muse's):
    the budget's opener is the token the two forms share (` to`), the
    head runs to `<|message|>`, and every recipient the assembler routes
    as reasoning is one - judged by its text, not by a list of forms."""
    t = wrapper(MUSE_SPECIALS, "muse-glimmer-30b", cls=MergingHF)
    hf = t._tokenizer

    def ids(text):
        return tuple(hf.encode(text))

    req = chat.parse_chat_request(
        {"messages": [{"role": "user", "content": "hi"}]}, "m"
    )
    prompt = chat.build_prompt(t, req)
    frame = ids("<|start|>assistant")
    assert tuple(prompt[-len(frame) :]) == frame
    limits = chat.reasoning_limits(t, prompt, 64)
    assert limits.frame == frame and limits.at_frame and not limits.opener_counted
    assert limits.start == ids(" to=")[:1] and limits.labels == ()
    assert limits.label_end == tuple(t.think_label_end_tokens) == ids("<|message|>")
    assert limits.mask_opener is False
    assert limits.label_means_reasoning(ids("=self"))
    assert limits.label_means_reasoning(ids("=") + ids("self"))
    assert not limits.label_means_reasoning(ids("=user"))
    assert not limits.label_means_reasoning(ids("=self_check"))
    assert limits.head_may_open(ids("=")) and not limits.head_may_open(ids("the"))
    # Harmony: a marker opener, no frame for the budget, the opener counted.
    harmony = chat.reasoning_limits(HARMONY, [], 64)
    assert harmony.frame == () and not harmony.at_frame and harmony.opener_counted
    assert harmony.mask_opener and harmony.head_may_open is None


def test_the_head_rule_holds_on_a_space_split_vocabulary():
    """FakeHF splits at spaces: ` to=` is the empty word and `to=`, so the
    opener the two forms share is the empty word and the rest of the
    opener (`to=`) is read from the head - `to=self` reasons, `to=user`
    answers, a word after the frame that is no recipient aborts."""
    hf = MUSE._tokenizer

    def ids(text):
        return tuple(hf.encode(text))

    req = chat.parse_chat_request(
        {"messages": [{"role": "user", "content": "hi"}]}, "m"
    )
    prompt = chat.build_prompt(MUSE, req)
    limits = chat.reasoning_limits(MUSE, prompt, 64)
    assert limits.start == ids(" to=")[:1] and hf.decode(limits.start) == ""
    assert limits.at_frame and limits.frame == ids("<|start|>assistant")
    assert limits.label_means_reasoning(ids("to=self"))
    assert limits.label_means_reasoning(ids("to= self"))
    assert not limits.label_means_reasoning(ids("to=user"))
    assert limits.head_may_open(ids("to")) and not limits.head_may_open(ids("hello"))
    # The stream: the head and the block count, the opener does not.
    tracker = ThinkingBudget(limits)
    for t in hf.encode(" to=self<|message|>x y<|eom|>"):
        tracker.observe(t, None)
    assert tracker.reasoning_tokens == 4 and not tracker.in_reasoning
    # ` hello` at the frame: the empty word opens a head, `hello` ends it.
    tracker = ThinkingBudget(limits)
    for t in hf.encode(" hello"):
        tracker.observe(t, None)
    assert tracker.reasoning_tokens == 0 and tracker._state == "normal"


@pytest.mark.parametrize(
    "header",
    [
        "commentary to=functions.x <|constrain|>json",
        "commentary to= functions.x",
        " to=functions.x<|channel|>commentary json",
        " to= functions.x <|channel|>commentary",
        " to=functions.x",
    ],
)
def test_the_harmony_parser_reads_the_recipient_in_each_place(header):
    call = harmony.parse_tool_call(header + '<|message|>{"a": 1}')
    assert call == {"name": "x", "arguments": {"a": 1}}


def test_parsers_refuse_what_is_not_a_call():
    with pytest.raises(ValueError):
        harmony.parse_tool_call("commentary<|message|>just text")
    with pytest.raises(ValueError):
        harmony.parse_tool_call("functions.x<|message|>{}")
    with pytest.raises(ValueError):
        harmony.parse_tool_call("commentary to=functions.x<|message|>[1, 2]")
    for name in ("get_weather!", "get_weather/now", "get_weather,json"):
        with pytest.raises(ValueError):
            harmony.parse_tool_call(f"commentary to=functions.{name}<|message|>{{}}")
    with pytest.raises(ValueError):
        atem.parse_tool_call("no block here")
    out = atem.parse_tool_call(
        '<atem:invoke name="f">\n<atem:parameter name="v">{"a": 1}</atem:parameter>\n'
        '<atem:parameter name="t">true</atem:parameter>\n</atem:invoke>'
    )
    assert out == {"name": "f", "arguments": {"v": {"a": 1}, "t": True}}


def muse_checkpoint(root, **config):
    """A tokenizer directory as a conversion writes it: a Muse vocabulary,
    Muse Glimmer's own template, `config` added to tokenizer_config.json."""
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import WhitespaceSplit
    from transformers import PreTrainedTokenizerFast

    words = ("<unk>", *MUSE_SPECIALS, "assistant", "to", "=", "self")
    backend = Tokenizer(WordLevel({w: i for i, w in enumerate(words)}, "<unk>"))
    backend.pre_tokenizer = WhitespaceSplit()
    hf = PreTrainedTokenizerFast(
        tokenizer_object=backend, unk_token="<unk>", eos_token="<|eot|>"
    )
    hf.chat_template = chat_template("muse-glimmer-30b")
    hf.save_pretrained(root)
    path = root / "tokenizer_config.json"
    path.write_text(json.dumps({**json.loads(path.read_text()), **config}))
    return root


@pytest.mark.parametrize("named_by", ["the template", "the checkpoint", "the model"])
def test_a_muse_vocabulary_parses_its_calls_with_atem(tmp_path, named_by):
    """mlx-lm has a parser of its own for the ATEM block (`muse_spark`),
    which reads every value as JSON. Its loader writes that name into a
    conversion's tokenizer_config.json, and its Muse Spark model names it
    as a default; either way a string argument that holds JSON text or a
    number must come back as the model wrote it."""
    if named_by == "the checkpoint":
        tok = tu.load(muse_checkpoint(tmp_path, tool_parser_type="muse_spark"))
    elif named_by == "the model":
        from mlx_beam._vendor.mlx_lm.models.muse_spark import TOKENIZER_DEFAULTS

        tok = tu.load(muse_checkpoint(tmp_path), defaults=TOKENIZER_DEFAULTS)
    else:
        tok = tu.load(muse_checkpoint(tmp_path))
    assert tok.think_markers.name == "muse" and tok.think_markers.calls_via_label
    tools = [
        {
            "type": "function",
            "function": {
                "name": "write_file",
                "parameters": {
                    "type": "object",
                    "properties": {"content": {"type": "string"}},
                },
            },
        }
    ]
    ladder = ToolCallParser(
        tok.tool_parser,
        tools,
        streaming=False,
        start=tok.tool_call_start,
        end=tok.tool_call_end,
        dialect=tok.tool_parser_type,
    )
    contents = ('{"a": 1}', "[1, 2]", "1e3", "12345", "true", "\nline one\n")
    read, repaired = {}, []
    for content in contents:
        block = (
            '<atem:function_calls>\n<atem:invoke name="write_file">\n'
            f'<atem:parameter name="content">{content}</atem:parameter>\n'
            "</atem:invoke>\n</atem:function_calls>"
        )
        calls, _ = ladder([(block, True)])
        # None: the block was no call for the ladder and went out as text.
        read[content] = (
            json.loads(calls[0]["function"]["arguments"])["content"] if calls else None
        )
        repaired += [content for call in calls if call.get("repair_actions")]
    assert read == {content: content for content in contents}
    assert not repaired
    assert tok.tool_parser_type == "atem"


def test_the_budget_asks_the_router_which_labels_are_reasoning():
    """One verdict for a label: the assembler's `route_label`, which the
    limits carry into the engine - so a label the API shows as reasoning
    is one the budget counts. The mask gets the label as the vocabulary
    writes it, with and without the leading space."""
    t = wrapper(HARMONY_SPECIALS, "gpt-oss-20b")
    hf = t._tokenizer
    hf._vocab[" analysis"] = len(hf._vocab) + 1
    limits = chat.reasoning_limits(t, [], 4)
    canonical = tuple(hf.encode("analysis"))
    spaced = (hf._vocab[" analysis"],)
    assert limits.labels == (canonical, spaced)
    verdict = limits.label_means_reasoning
    assert verdict(canonical) and verdict(spaced)
    assert verdict(tuple(hf.encode("analysis ")))
    assert not verdict(tuple(hf.encode("final")))
    assert not verdict(tuple(hf.encode("commentary to=functions.get_weather")))
    # A family whose label folds into the opener (Muse) carries none.
    assert chat.reasoning_limits(MUSE, [], 4).labels == ()


def test_a_family_without_a_switch_refuses_thinking_off():
    """Muse: no template switch, and a primed answer keeps the reasoning
    inside it - so the request is refused, with and without tools, and
    pointed at the effort word."""
    from mlx_beam.api.errors import ApiError

    for body in (
        {"messages": [{"role": "user", "content": "hi"}], "enable_thinking": False},
        {
            "messages": [{"role": "user", "content": "hi"}],
            "enable_thinking": False,
            "tools": TOOLS,
        },
        {"messages": [{"role": "user", "content": "hi"}], "reasoning_effort": "none"},
    ):
        req = chat.parse_chat_request(body, "m")
        with pytest.raises(ApiError) as e:
            chat.build_prompt(MUSE, req)
        assert e.value.status == 400 and "reasoning_effort: low" in str(e.value)
        assert e.value.param == "enable_thinking"
    # Thinking on, and an effort word, render as before.
    on = chat.parse_chat_request({"messages": [{"role": "user", "content": "hi"}]}, "m")
    assert initial_state(MUSE, chat.build_prompt(MUSE, on)) == ("frame", "")
    # A budget of zero is refused too, no re-render; an effort word added
    # to it would leave the budget as it is, so the hint names the bound.
    zero = chat.parse_chat_request(
        {"messages": [{"role": "user", "content": "hi"}], "max_reasoning_tokens": 0},
        "m",
    )
    with pytest.raises(ApiError) as e:
        chat.to_generation_request(MUSE, zero)
    assert e.value.status == 400 and "max_reasoning_tokens at least 3" in str(e.value)
    assert "effort" not in str(e.value)
    assert zero.template_kwargs.get("enable_thinking") is not False


def _refused(tokenizer, req):
    """The 400 `build_prompt` raises for `req` on `tokenizer`."""
    from mlx_beam.api.errors import ApiError

    with pytest.raises(ApiError) as e:
        chat.build_prompt(tokenizer, req)
    assert e.value.status == 400
    return e.value


def test_the_messages_refusal_names_the_fields_of_messages():
    """Messages bounds reasoning through thinking.budget_tokens and takes the
    effort word as output_config.effort: the refusal names those two."""
    from mlx_beam.api import messages

    req = messages.parse_messages_request(
        {
            "max_tokens": 64,
            "messages": [{"role": "user", "content": "hi"}],
            "thinking": {"type": "disabled"},
        },
        "m",
    )
    err = _refused(MUSE, req.chat)
    assert err.param == "thinking"
    assert "budget_tokens" in str(err)
    assert "ask for less with output_config.effort: low" in str(err)


def test_the_responses_refusal_names_reasoning_effort_and_the_bound_read_first():
    """Responses takes the effort word as reasoning.effort, and reads
    max_reasoning_tokens before reasoning.max_tokens: the refusal names the
    word as Responses takes it and the bound as it is read first."""
    from mlx_beam.api import responses

    req = responses.parse_responses_request(
        {"input": "hi", "reasoning": {"effort": "none"}}, "m"
    )
    err = _refused(MUSE, req.chat)
    assert err.param == "reasoning.effort"
    assert "reasoning.effort: low" in str(err)
    assert "max_reasoning_tokens of at least 3" in str(err)
    assert "reasoning_effort" not in str(err)
    assert "reasoning.max_tokens" not in str(err)


def test_the_refusal_of_thinking_off_names_a_bound_that_is_served():
    """Muse refuses a budget below its smallest block too: the refusal of
    thinking off names the bound as that refusal does, at the smallest
    block, and the request with that bound in place of the switch is served.
    A refusal of the server's default names it the same way."""
    for surface, off, bound, name in (
        ("chat", {"enable_thinking": False}, {}, "max_reasoning_tokens"),
        (
            "messages",
            {"thinking": {"type": "disabled"}},
            {"thinking": {"type": "enabled"}},
            "thinking.budget_tokens",
        ),
        ("responses", {"reasoning": {"effort": "none"}}, {}, "max_reasoning_tokens"),
    ):
        with pytest.raises(ApiError) as e:
            _generation(MUSE, surface, off)
        assert f"bound it with {name} of at least 3" in str(e.value), surface
        fixed, _, _ = _follow(surface, bound, f"give {name} at least 3")
        assert _generation(MUSE, surface, fixed).reasoning.max_tokens == 3
    off = RequestDefaults.resolve(
        flags={"chat_template_args": {"enable_thinking": False}}
    )
    for surface, name in (
        ("chat", "max_reasoning_tokens"),
        ("messages", "thinking.budget_tokens"),
    ):
        with pytest.raises(ApiError) as e:
            _generation(MUSE, surface, {}, off)
        assert f"with it, {name} of at least 3 bounds the reasoning" in str(e.value)


def test_a_surface_the_table_does_not_know_gets_the_chat_text():
    """A guard: a surface outside the table falls back to the chat wording,
    not to a KeyError."""
    req = chat.parse_chat_request(
        {"messages": [{"role": "user", "content": "hi"}], "enable_thinking": False},
        "m",
    )
    req.surface = "other"
    err = _refused(MUSE, req)
    assert err.param == "enable_thinking"
    assert "reasoning_effort: low" in str(err)


def test_without_an_effort_kwarg_the_refusal_names_only_the_bound():
    """A template without an effort kwarg drops an effort word on the floor,
    so the advice names the bound alone - on chat and on Responses."""
    from mlx_beam.api import responses
    from tests.stub_tokenizer import StubTokenizer

    class NoSwitch(StubTokenizer):
        thinking_switch = None

    req = chat.parse_chat_request(
        {"messages": [{"role": "user", "content": "hi"}], "enable_thinking": False},
        "m",
    )
    err = _refused(NoSwitch(), req)
    assert "max_reasoning_tokens" in str(err)
    assert "reasoning_effort: low" not in str(err)
    req = responses.parse_responses_request(
        {"input": "hi", "reasoning": {"effort": "none"}}, "m"
    )
    err = _refused(NoSwitch(), req.chat)
    assert err.param == "reasoning.effort"
    assert "reasoning.max_tokens" in str(err)
    assert "reasoning.effort: low" not in str(err)


def test_developer_is_rendered_as_the_template_takes_it():
    """gpt-oss's template names the role and renders it like system: native;
    a template that writes any role into the frame never saw the word,
    so the message goes in as system."""
    from jinja2 import Environment

    from mlx_beam.api import roles

    assert roles.developer_rendering(HARMONY) == "native"

    class Generic:
        chat_template = (
            "{% for m in messages %}<|{{ m.role }}|>{{ m.content }}{% endfor %}"
        )

        def apply_chat_template(
            self, messages, add_generation_prompt=True, tokenize=True, **kw
        ):
            text = (
                Environment().from_string(self.chat_template).render(messages=messages)
            )
            return text.split("<|")[1:] if tokenize else text

    generic = Generic()
    assert roles.developer_rendering(generic) == "as system"
    dev = [{"role": "developer", "content": "rules"}, {"role": "user", "content": "hi"}]
    assert roles.for_template(generic, dev)[0]["role"] == "system"
    assert roles.for_template(HARMONY, dev)[0]["role"] == "developer"


def test_budget_forces_the_whole_close_sequence():
    """Harmony closes the analysis channel by opening the final one: six
    tokens the queue forces after the free token, all flagged."""
    END, START, ASSISTANT, CHANNEL, FINAL, MESSAGE = 40, 41, 42, 43, 44, 45
    limits = ReasoningLimits(
        start=(CHANNEL, 46, MESSAGE),
        end=(END,),
        close=(END, START, ASSISTANT, CHANNEL, FINAL, MESSAGE),
        seeded=True,
        max_tokens=4,
    )
    tracker = ThinkingBudget(limits)
    steps = Steps(tracker, list(range(10, 30)))
    out = steps.run(13)
    # Four counted tokens (the end marker leaves the block, the rest of the
    # close is the answer's opener), then the forced six.
    assert out[:10] == [10, 11, 12, 13, END, START, ASSISTANT, CHANNEL, FINAL, MESSAGE]
    assert tracker.reasoning_tokens == 4 and tracker.thinking_truncated
    assert steps.forced[:10] == [False] * 4 + [True] * 6
    assert not any(steps.forced[10:]) and not tracker.in_reasoning


THINKING = tu.TokenizerWrapper(FakeHF(("<think>", "</think>"), NO_SWITCH))


@pytest.mark.parametrize(
    "wrapped, opening, close, stop",
    [
        (
            HARMONY,
            ["<|channel|>", "analysis", "<|message|>"],
            [
                "<|end|>",
                "<|start|>",
                "assistant",
                "<|channel|>",
                "final",
                "<|message|>",
            ],
            None,
        ),
        (
            MUSE,
            [" to", "=self", "<|message|>"],
            ["<|eom|>", "<|start|>", "assistant", " to", "=user", "<|message|>"],
            None,
        ),
        # The start of the stop string holds the model's `<` with the close.
        (THINKING, ["<think>"], ["\n", "</think>", "\n\n"], "<\n\nUser:"),
    ],
    ids=["harmony", "muse", "pair"],
)
def test_an_output_that_ends_within_the_forced_close_shows_none_of_it(
    wrapped, opening, close, stop
):
    """The budget runs out and `max_tokens` cuts the close after each of its
    tokens: no marker of it is in the answer or its log probabilities, and the
    model's own text before it is whole."""
    words = [f"w{i} <" for i in range(20, 26)]
    pieces = [*opening, *words, *close, "Hi"]
    # Muse's vocabulary has ` to`, `=` and both words behind the `=`.
    tok = ScriptTokenizer(wrapped, ["<|start|>", "assistant", *pieces, "="])
    prompt = tok.ids(["<|start|>", "assistant"])
    limits = replace(limits_for(tok, prompt), max_tokens=5, close=tuple(tok.ids(close)))
    _tracker, steps = steps_over(tok, limits, pieces, prompt[-1:])
    begin = steps.out.index(limits.close[0])
    assert steps.out[begin : begin + len(limits.close)] == list(limits.close)
    for cut in range(1, len(limits.close) + 1):
        asm = TextAssembler(
            tok, prompt_tokens=prompt, stop_words=[stop] if stop else None
        )
        content = reasoning = ""
        for event in tracked_events(limits, steps.out[: begin + cut], finish="length"):
            delta = asm.feed(event)
            content, reasoning = content + delta.content, reasoning + delta.reasoning
        assert not content.strip(), cut
        written = tok.decode(steps.out[:begin]).removeprefix("".join(opening))
        assert reasoning.rstrip("\n") == written, cut
        if close[-1].startswith("<"):
            assert not any(shown for _, shown in asm.pending_events), cut


@pytest.mark.parametrize("route", [True, False], ids=["routed", "inline"])
@pytest.mark.parametrize(
    "stop", ["\u20ac", "\u20ac<", None], ids=["character", "into-the-close", "token"]
)
def test_harmony_stops_over_the_character_the_close_waited_for(stop, route):
    """The budget runs out after the first byte of a euro sign and the close
    waits for the character: a stop string on it, or on it and the close,
    matches, and a stop token after the close keeps it whole."""
    pieces = [
        "<|channel|>", "analysis", "<|message|>", "w20 ", "w21 ", "<E2>", "<82>",
        "<AC>", "w22 ", "<|end|>", "<|start|>", "assistant", "<|channel|>", "final",
        "<|message|>", "Hi",
    ]  # fmt: skip
    tok = EuroScriptTokenizer(HARMONY, pieces)
    prompt = tok.ids(["<|start|>", "assistant"])
    limits = replace(limits_for(tok, prompt), max_tokens=6)
    tracker, steps = steps_over(tok, limits, pieces, prompt[-1:])
    # The two bytes after the first went over the budget.
    assert tracker.reasoning_tokens == 8
    end = 8 + len(limits.close)
    assert steps.out[8:end] == list(limits.close), steps.out
    asm = TextAssembler(
        tok,
        prompt_tokens=prompt,
        stop_words=[stop] if stop else None,
        route_thinking=route,
    )
    reasoning = content = ""
    for event in tracked_events(limits, steps.out[:end], eos=tok.eos):
        delta = asm.feed(event)
        reasoning, content = reasoning + delta.reasoning, content + delta.content
        if delta.finish_reason:
            break
    assert delta.finish_reason == "stop" and asm.stopped == (stop is not None)
    shown = "w20 w21 " + ("" if stop else "\u20ac")
    if route:
        assert (reasoning, content) == (shown, "")
    elif stop:
        assert content == "<|channel|>analysis<|message|>" + shown
    else:
        assert content.startswith("<|channel|>analysis<|message|>" + shown), content
        assert "\ufffd" not in content


def test_effort_is_passed_through_by_templates_that_do_not_check():
    """gpt-oss writes `Reasoning: <word>` into the system prompt, Muse
    `Reasoning strength: <word>` from another kwarg; neither refuses a
    word, so the client's word goes in unchanged and no set is claimed."""
    cap = effort_capability(HARMONY)
    assert cap.describe() == {
        "source": "template",
        "kwarg": "reasoning_effort",
        "validates": False,
    }
    cap = effort_capability(MUSE)
    assert cap.kwarg == "reasoning_strength" and not cap.validates
    messages = [{"role": "user", "content": "hi"}]
    for tok, kwarg, line in (
        (HARMONY, "reasoning_effort", "Reasoning: max\n"),
        (MUSE, "reasoning_strength", "Reasoning strength: max."),
    ):
        req = chat.parse_chat_request(
            {"messages": messages, "reasoning_effort": "max"}, "m"
        )
        chat.build_prompt(tok, req)
        assert req.template_kwargs[kwarg] == "max"
        text = tok.apply_chat_template(messages, tokenize=False, **req.template_kwargs)
        assert line in text


def test_a_recipient_marker_inside_the_answer_is_text():
    """` to=` opens a label only at the message's frame - right after
    `<|start|>assistant` - where the recipient goes. In the answer it is
    what the model wrote (`send(msg, to=addr)`), not a label that swallows
    the rest of the reply."""
    pieces = [
        "<|channel|>", "final", "<|message|>", "Use send(msg,", " to=", "addr)",
        " and go.",
    ]  # fmt: skip
    content, reasoning, calls, _ = run(ScriptTokenizer(HARMONY, pieces), pieces)
    assert content == "Use send(msg, to=addr) and go." and reasoning == "" and not calls
    pieces = [
        " to=", "user", "<|message|>", "Call send(x,", " to=", "y).",
    ]  # fmt: skip
    content, reasoning, calls, _ = run(ScriptTokenizer(MUSE, pieces), pieces)
    assert content == "Call send(x, to=y)." and reasoning == "" and not calls
    # At the frame the same text is the recipient, as before.
    pieces = [
        " to=", "self", "<|message|>", "think", "<|eom|>", "<|start|>", "assistant",
        "<|message|>", "answer", " to=", "x",
    ]  # fmt: skip
    content, reasoning, calls, _ = run(ScriptTokenizer(MUSE, pieces), pieces)
    assert reasoning == "think" and content == "answer to=x"


def test_muse_opener_survives_the_trimmed_leading_space():
    """The detokenizer drops the space a sequence starts with, so the first
    recipient arrives as `to=self`; it is the frame's opener all the same,
    and the reasoning goes where it belongs instead of into the answer."""
    pieces = [
        "to=", "self", "<|message|>", "plan ", "first", "<|eom|>", "<|start|>",
        "assistant", " to=", "user", "<|message|>", "Done.",
    ]  # fmt: skip
    content, reasoning, calls, asm = run(ScriptTokenizer(MUSE, pieces), pieces)
    assert reasoning == "plan first" and content == "Done." and not calls
    # The same for a tool named at the frame without the space.
    block = (
        '<atem:function_calls>\n<atem:invoke name="get_weather">\n'
        '<atem:parameter name="city">Kiel</atem:parameter>\n'
        "</atem:invoke>\n</atem:function_calls>"
    )
    pieces = ["to=", "get_weather", "<|message|>", block[:30], block[30:]]
    content, reasoning, calls, _ = run(ScriptTokenizer(MUSE, pieces), pieces, TOOLS)
    assert reasoning == "" and content == ""
    assert calls[0]["function"]["arguments"] == '{"city": "Kiel"}'


HEAD = ["<|channel|>", "commentary to=functions.get_weather", "<|message|>"]


def ended(body, finish):
    """A gpt-oss call with `body`, ended by its marker as an EOS token, by
    another EOS token, by `max_tokens` or by a stop string."""
    pieces = [*HEAD, *body, "<|call|>", "STOP"]
    tok = ScriptTokenizer(HARMONY, pieces)
    tok.eos_token_ids = {tok.eos, *tok.ids(["<|call|>"])}
    asm = TextAssembler(tok, prompt_tokens=[], tools=TOOLS, stop_words=["STOP"])
    last, reason = {
        "marker": (["<|call|>"], "stop"),
        "other eos": ([""], "stop"),
        "limit": ([], "length"),
        "stop string": (["STOP"], None),
    }[finish]
    ids = tok.ids([*HEAD, *body, *last])
    evs = [TokenEvent(t, -0.1) for t in ids[:-1]]
    evs.append(TokenEvent(ids[-1], -0.1, reason))
    deltas = [asm.feed(e) for e in evs]
    calls = [c for d in deltas for c in d.tool_calls]
    content = "".join(d.content for d in deltas)
    return calls, content, deltas[-1].finish_reason, asm.pending_events


@pytest.mark.parametrize(
    "body",
    ['{"city": "Oslo",}', '{"city": "Oslo"', '```json\n{"city": "Oslo"}\n```'],
)
def test_a_harmony_call_its_own_marker_ends_is_mended(body):
    """The marker is an EOS token too, so the stream ends with it."""
    calls, content, finish, _ = ended([body], "marker")
    assert [c["function"]["arguments"] for c in calls] == ['{"city": "Oslo"}']
    assert calls[0]["repair_actions"] == ["json repaired"]
    assert (content, finish) == ("", "tool_calls")


@pytest.mark.parametrize("finish", ["other eos", "limit", "stop string"])
@pytest.mark.parametrize("body", ['{"city": "Oslo",}', '{"city": "Oslo"'])
def test_a_harmony_call_that_was_cut_is_not_mended(body, finish):
    calls, content, reason, _ = ended([body], finish)
    assert not calls and content == "".join([*HEAD, body])
    assert reason == ("length" if finish == "limit" else "stop")


def test_a_readable_gemma_call_that_was_cut_stays_one():
    """Its channel has a label too, but no call comes through it."""
    wrapped = SimpleNamespace(
        think_markers=families.think_markers(GEMMA_SPECIALS),
        think_start="<|channel>",
        think_end="<channel|>",
        tool_call_start=gemma4.tool_call_start,
        tool_call_end=gemma4.tool_call_end,
        tool_parser=gemma4.parse_tool_call,
        tool_parser_type="gemma4",
        structural_markers=(),
    )
    pieces = [gemma4.tool_call_start, "call:get_weather{}"]
    tok = ScriptTokenizer(wrapped, pieces)
    asm = TextAssembler(tok, prompt_tokens=[], tools=TOOLS)
    first, last = tok.ids(pieces)
    asm.feed(TokenEvent(first, -0.1))
    delta = asm.feed(TokenEvent(last, -0.1, "length"))
    assert [c["function"]["arguments"] for c in delta.tool_calls] == ["{}"]


def test_mending_a_harmony_call_leaves_the_name_of_its_tool():
    head = ["<|channel|>", "commentary to=functions.set-True", "<|message|>"]
    pieces = [*head, '{"on": True}', "<|call|>"]
    tok = ScriptTokenizer(HARMONY, pieces)
    tok.eos_token_ids = {tok.eos, *tok.ids(["<|call|>"])}
    tools = [
        {"type": "function", "function": {"name": name, "parameters": {}}}
        for name in ("set-True", "set-true")
    ]
    asm = TextAssembler(tok, prompt_tokens=[], tools=tools)
    ids = tok.ids(pieces)
    deltas = [asm.feed(TokenEvent(t, -0.1)) for t in ids[:-1]]
    deltas.append(asm.feed(TokenEvent(ids[-1], -0.1, "stop")))
    [call] = [c["function"] for d in deltas for c in d.tool_calls]
    assert (call["name"], call["arguments"]) == ("set-True", '{"on": true}')


def test_a_stop_string_found_at_the_marker_cuts_a_harmony_call():
    """The detokenizer holds the space until the stream ends, so the stop
    string matches at the marker: the rest of the call is no whole one."""
    pieces = [*HEAD, '{"city": "Oslo and Berlin"}', " ", "<|call|>"]
    tok = EuroScriptTokenizer(HARMONY, pieces)
    tok.eos_token_ids = {tok.eos, *tok.ids(["<|call|>"])}
    asm = TextAssembler(tok, prompt_tokens=[], tools=TOOLS, stop_words=['lin"} '])
    ids = tok.ids(pieces)
    deltas = [asm.feed(TokenEvent(t, -0.1)) for t in ids[:-1]]
    deltas.append(asm.feed(TokenEvent(ids[-1], -0.1, "stop")))
    assert not any(d.tool_calls for d in deltas)
    text = "".join(d.content for d in deltas)
    assert text == "".join([*HEAD, '{"city": "Oslo and Ber'])
    assert deltas[-1].finish_reason == "stop"


def test_a_harmony_call_nothing_can_mend_comes_back_without_the_eos():
    calls, content, finish, listed = ended(["{no"], "marker")
    assert not calls and content == "".join([*HEAD, "{no"]) and finish == "stop"
    assert [shown for _, shown in listed] == [True] * 4 + [False]


@pytest.mark.parametrize(
    "finish, is_call",
    [("marker", True), ("other eos", False), ("limit", False), ("stop string", False)],
)
def test_a_harmony_call_without_a_body_is_one_when_its_marker_ends_it(finish, is_call):
    """Cut before its arguments, it is no call without arguments."""
    calls, content, _, _ = ended([], finish)
    assert [c["function"]["arguments"] for c in calls] == ["{}"] * is_call
    assert content == ("" if is_call else "".join(HEAD))


def test_responses_errors_name_the_responses_fields():
    """A refused effort word or budget on Responses is reported under the
    field of that surface, not under the chat name it is read into."""
    from mlx_beam.api import responses
    from mlx_beam.api.errors import ApiError

    bogus = {"input": "hi", "reasoning": {"effort": "bogus"}}
    with pytest.raises(ApiError) as e:
        req = responses.parse_responses_request(bogus, "m")
        chat.build_prompt(HARMONY, req.chat)
    assert "reasoning.effort" in str(e.value)
    assert "reasoning_effort" not in str(e.value)
    assert e.value.param == "reasoning.effort"
    with pytest.raises(ApiError) as e:
        responses.parse_responses_request(
            {"input": "hi", "reasoning": {"max_tokens": -1}}, "m"
        )
    assert e.value.param == "reasoning.max_tokens"
    assert "reasoning.max_tokens must be at least 0" in str(e.value)


def test_the_ladder_refusal_names_the_responses_field():
    """A template that rejects every effort level: the refusal names the
    field of the surface the word came in on."""
    from mlx_beam.api import responses
    from tests.test_reasoning import LevelTokenizer

    tok = LevelTokenizer()
    tok.accepted = ()
    req = responses.parse_responses_request(
        {"input": "hi", "reasoning": {"effort": "high"}}, "m"
    )
    err = _refused(tok, req.chat)
    assert "high, xhigh, medium" in str(err)
    assert err.param == "reasoning.effort"


def test_an_effort_word_lifts_the_server_default_on_responses():
    """A server default that switched thinking off and an effort word in
    the request: the word asks for thinking, as it does on chat."""
    from mlx_beam.api import responses
    from mlx_beam.api.defaults import RequestDefaults

    d = RequestDefaults.resolve(
        flags={"chat_template_args": {"enable_thinking": False}}
    )
    req = responses.parse_responses_request(
        {"input": "hi", "reasoning": {"effort": "low"}}, "m", d
    )
    assert "enable_thinking" not in req.chat.template_kwargs
    assert initial_state(MUSE, chat.build_prompt(MUSE, req.chat)) == ("frame", "")


def test_a_refusal_from_the_server_default_names_the_switch():
    """Thinking off by the server's default on a model that cannot switch
    it: the 400 says so and names the switch of the surface - the bound
    alone runs into the same 400. A request that switched it off itself
    gets the hint without the default."""
    from mlx_beam.api import messages, responses
    from mlx_beam.api.defaults import RequestDefaults
    from tests.stub_tokenizer import StubTokenizer

    class NoSwitch(StubTokenizer):
        thinking_switch = None

    d = RequestDefaults.resolve(
        flags={"chat_template_args": {"enable_thinking": False}}
    )
    user = [{"role": "user", "content": "hi"}]
    for tok in (MUSE, NoSwitch()):
        cases = (
            (
                chat.parse_chat_request({"messages": user}, "m", d),
                "enable_thinking: true",
            ),
            (
                responses.parse_responses_request({"input": "hi"}, "m", d).chat,
                "enable_thinking: true",
            ),
            (
                messages.parse_messages_request(
                    {"max_tokens": 8, "messages": user}, "m", d
                ).chat,
                "thinking: {type: enabled}",
            ),
        )
        for req, switch in cases:
            err = _refused(tok, req)
            assert "server's default" in str(err)
            assert switch in str(err)
            assert "or bound it" not in str(err)
    # Switched off by the request itself: no default to speak of.
    req = chat.parse_chat_request({"messages": user, "enable_thinking": False}, "m", d)
    assert "default" not in str(_refused(MUSE, req))


HI = [{"role": "user", "content": "hi"}]
DEFAULTS = chat.DEFAULTS
RESERVE = RequestDefaults.resolve(flags={"min_response_tokens": 512})
# The first limit a reserve of 512 leaves a block on Muse: the reserve, the
# opener and the close's five tokens beside the budget, the block's three.
ROOM = 512 + 1 + 5 + 3
# The answer's limit under the name each surface reads first.
ANSWER = {
    "chat": "max_completion_tokens",
    "messages": "max_tokens",
    "responses": "max_output_tokens",
}


# A user turn of 600 words; the fixture writes each word as one token.
TEXT = " ".join(["w"] * 600)


def _request(surface, fields, defaults=DEFAULTS, text="hi"):
    """One user turn sent in on `surface`, parsed."""
    turn = [{"role": "user", "content": text}]
    if surface == "chat":
        return chat.parse_chat_request({"messages": turn, **fields}, "m", defaults)
    if surface == "messages":
        body = {"max_tokens": 600, "messages": turn, **fields}
        return messages.parse_messages_request(body, "m", defaults)
    return responses.parse_responses_request({"input": text, **fields}, "m", defaults)


def _generation(tok, surface, fields, defaults=DEFAULTS, max_context=None, text="hi"):
    """The generation request for one user turn sent in on `surface`."""
    module = {"chat": chat, "messages": messages, "responses": responses}[surface]
    req = _request(surface, fields, defaults, text)
    return module.to_generation_request(tok, req, defaults, max_context)


def _prompt(surface, fields, defaults=DEFAULTS, text="hi"):
    """The length of Muse's prompt for that turn."""
    req = _request(surface, fields, defaults, text)
    return len(chat.build_prompt(MUSE, getattr(req, "chat", req)))


def _no_block(tok, surface, fields, defaults=DEFAULTS, max_context=None, text="hi"):
    """The 400 for a budget that holds no block on a model without a switch."""
    with pytest.raises(ApiError) as e:
        _generation(tok, surface, fields, defaults, max_context, text)
    assert e.value.status == 400
    assert str(e.value).startswith("this model cannot switch its reasoning off")
    return e.value


def _follow(
    surface, fields, err, defaults=DEFAULTS, context=None, text="hi", lower=False
):
    """(fields, text, context) as the refusal says to change them: every
    'at least', the user's turn cut to leave what the context must hold
    (the context stays), the server's --max-context where it names one;
    with `lower` the reserve's 'at most' in place of the answer's limit,
    the turn and the context."""
    fields = json.loads(json.dumps(fields))
    said = str(err)
    changes = re.findall(r"give (\S+) at least (\d+)", said)
    if lower:
        changes = [c for c in changes if c[0] != ANSWER[surface]]
        changes += re.findall(r"give (\S+) at most (\d+)", said)
    for name, value in changes:
        *outer, last = name.split(".")
        target = fields
        for key in outer:
            target = target.setdefault(key, {})
        target[last] = int(value)
    if lower:
        return fields, text, context
    shorter = re.search(r"shorten the prompt to leave (\d+) tokens", said)
    if shorter:
        cut = int(shorter.group(1)) - (
            context - _prompt(surface, fields, defaults, text)
        )
        words = text.split(" ")
        assert 0 < cut < len(words), f"no turn leaves {shorter.group(1)}: {said}"
        text = " ".join(words[:-cut])
    server = re.search(r"--max-context at least (\d+)", said)
    if server:
        context = int(server.group(1))
    return fields, text, context


def _served(surface, fields, err, defaults=DEFAULTS, max_context=None, text="hi"):
    """The budget of the request with the refusal's changes made, both ways
    where the reserve can be lowered instead."""
    limits = []
    for lower in (False, True):
        if lower and "(or give" not in str(err):
            continue
        fixed, turn, context = _follow(
            surface, fields, err, defaults, max_context, text, lower
        )
        gen = _generation(MUSE, surface, fixed, defaults, context, turn)
        limits.append(gen.reasoning.max_tokens)
    return limits


@pytest.mark.parametrize("bound", [0, 1, 2])
def test_a_bound_below_the_smallest_block_is_refused_without_a_switch(bound):
    """Refused on every surface, with and without tools, whichever alias
    carried the bound; the hint names the bound as the surface reads it
    first, and the request with that bound is served. An effort word is
    no way out: added, it leaves the bound as it is."""
    cases = [
        ("chat", {"max_reasoning_tokens": bound}),
        ("chat", {"max_reasoning_tokens": bound, "tools": TOOLS}),
        ("chat", {"thinking_token_budget": bound}),
        ("messages", {"thinking": {"type": "enabled", "budget_tokens": bound}}),
        ("responses", {"reasoning": {"max_tokens": bound}}),
        ("responses", {"max_reasoning_tokens": bound}),
    ]
    for surface, fields in cases:
        err = _no_block(MUSE, surface, fields)
        name = (
            "thinking.budget_tokens"
            if surface == "messages"
            else "max_reasoning_tokens"
        )
        assert err.param == name, fields
        assert f"takes 3 tokens: a budget of {bound} holds none" in str(err)
        assert f"give {name} at least 3" in str(err)
        assert "effort" not in str(err), fields
        assert _served(surface, fields, err) == [3], fields


def test_a_bound_that_holds_the_smallest_block_is_served():
    gen = _generation(MUSE, "chat", {"max_reasoning_tokens": 3})
    assert gen.reasoning.max_tokens == 3
    gen = _generation(MUSE, "chat", {"max_reasoning_tokens": 3, "tools": TOOLS})
    assert gen.reasoning.max_tokens == 3
    thinking = {"type": "enabled", "budget_tokens": 3}
    assert (
        _generation(MUSE, "messages", {"thinking": thinking}).reasoning.max_tokens == 3
    )
    gen = _generation(MUSE, "responses", {"reasoning": {"max_tokens": 3}})
    assert gen.reasoning.max_tokens == 3
    assert _generation(MUSE, "chat", {}).reasoning.max_tokens is None


def test_a_reserve_that_leaves_no_block_is_refused_without_a_switch():
    """The reserve, with the opener and the close's tail beside the budget,
    cuts it below the smallest block: refused under the answer's limit as
    chat reads it first, whichever name the client sent, with a reserve
    that leaves a block as the other way; either change is served."""
    for fields in (
        {"max_completion_tokens": 64},
        {"max_tokens": 64},
        {"max_completion_tokens": 64, "tools": TOOLS},
        # An effort word bounds nothing; the reserve still takes the room.
        {"max_completion_tokens": 64, "reasoning_effort": "low"},
        # A bound of the request's own that holds a block does not help.
        {"max_completion_tokens": 64, "max_reasoning_tokens": 100},
    ):
        err = _no_block(MUSE, "chat", fields, RESERVE)
        assert err.param == "max_completion_tokens" and err.code is None
        assert (
            "the answer's reserve of 512 tokens leaves max_completion_tokens 64 "
            "no room for one" in str(err)
        )
        assert f"give max_completion_tokens at least {ROOM}" in str(err)
        assert "(or give min_response_tokens at most 55)" in str(err)
        assert _served("chat", fields, err, RESERVE) == [3, 3], fields
    for max_tokens in (516, 517, 518, ROOM - 1):
        _no_block(MUSE, "chat", {"max_completion_tokens": max_tokens}, RESERVE)
    gen = _generation(MUSE, "chat", {"max_completion_tokens": ROOM}, RESERVE)
    assert gen.reasoning.max_tokens == 3
    # A limit of exactly what the block spends: a reserve of 0 is the other way.
    fields = {"max_completion_tokens": ROOM - 512}
    err = _no_block(MUSE, "chat", fields, RESERVE)
    assert "(or give min_response_tokens at most 0)" in str(err)
    assert _served("chat", fields, err, RESERVE) == [3, None]
    # The request's own reserve, and one that beats the server's.
    err = _no_block(MUSE, "chat", {"max_tokens": 64, "min_response_tokens": 60})
    assert "reserve of 60 tokens" in str(err) and "at least 69" in str(err)
    fields = {"max_tokens": 600, "min_response_tokens": 64}
    assert _generation(MUSE, "chat", fields, RESERVE).reasoning.max_tokens == 530


def test_a_bound_and_a_reserve_that_hold_no_block_are_named_together():
    """Both causes in one refusal: the client that makes both changes is
    served, not sent to a second 400."""
    fields = {"max_completion_tokens": 64, "max_reasoning_tokens": 0}
    err = _no_block(MUSE, "chat", fields, RESERVE)
    assert err.param == "max_reasoning_tokens"
    assert "a budget of 0 holds none, and the answer's reserve" in str(err)
    assert _served("chat", fields, err, RESERVE) == [3, 3]


def test_the_reserve_refusal_names_the_fields_of_the_surface():
    """Responses calls the answer's limit max_output_tokens; Messages has
    no field for the reserve, so its hint names the limit alone."""
    fields = {"max_output_tokens": 64}
    err = _no_block(MUSE, "responses", fields, RESERVE)
    assert err.param == "max_output_tokens"
    assert "leaves max_output_tokens 64 no room" in str(err)
    assert (
        f"give max_output_tokens at least {ROOM} "
        "(or give min_response_tokens at most 55)" in str(err)
    )
    assert _served("responses", fields, err, RESERVE) == [3, 3]
    fields = {"max_tokens": 64}
    err = _no_block(MUSE, "messages", fields, RESERVE)
    assert err.param == "max_tokens"
    assert "the server's reserve of 512 tokens" in str(err)
    assert f"give max_tokens at least {ROOM}" in str(err)
    assert "min_response_tokens" not in str(err)
    assert _served("messages", fields, err, RESERVE) == [3]
    thinking = {"type": "enabled", "budget_tokens": 64}
    fields = {"max_tokens": 600, "thinking": thinking}
    assert _generation(MUSE, "messages", fields, RESERVE).reasoning.max_tokens == 64


def test_a_context_that_leaves_no_block_is_refused_as_too_long():
    """The context, not the request's limit, is what the reserve leaves no
    room in: the refusal says so with the code of a prompt that is too
    long, and names no limit the request already has - also when the
    limit is exactly the room. A limit that is short too is named beside
    the context; the shorter prompt and the changes named are served in
    the same context. A context that holds the room names no context."""
    prompt = _prompt("chat", {}, RESERVE, TEXT)
    for max_tokens in (4000, ROOM):
        fields = {"max_completion_tokens": max_tokens}
        context = prompt + ROOM - 1
        err = _no_block(MUSE, "chat", fields, RESERVE, context, TEXT)
        assert err.code == "context_length_exceeded" and err.param is None
        assert f"leaves the {ROOM - 1} tokens left in the context no room" in str(err)
        assert "max_completion_tokens" not in str(err)
        assert f"shorten the prompt to leave {ROOM} tokens in the context" in str(err)
        assert "(or give min_response_tokens at most 511)" in str(err)
        assert _served("chat", fields, err, RESERVE, context, TEXT) == [3, 3]
    gen = _generation(MUSE, "chat", fields, RESERVE, prompt + ROOM, TEXT)
    assert gen.reasoning.max_tokens == 3
    fields = {"max_completion_tokens": 64}
    err = _no_block(MUSE, "chat", fields, RESERVE, prompt + 100, TEXT)
    assert err.code == "context_length_exceeded"
    assert err.param == "max_completion_tokens"
    assert "max_completion_tokens 64 and the 100 tokens left in the context" in str(err)
    assert _served("chat", fields, err, RESERVE, prompt + 100, TEXT) == [3, 3]
    err = _no_block(MUSE, "chat", fields, RESERVE, prompt + ROOM, TEXT)
    assert err.code is None and err.param == "max_completion_tokens"
    assert "context" not in str(err)


def test_a_context_short_of_the_reserve_names_the_room_of_a_block():
    """A context that cannot hold even the answer's reserve: on Muse the
    refusal names the room the reserve and the smallest block need, so the
    prompt cut as it says is served. A family that can leave its block out
    keeps the refusal of the reserve alone."""
    for surface, fields, ways in (
        ("chat", {"max_completion_tokens": 4000}, [3, 3]),
        ("messages", {"max_tokens": 4000}, [3]),
        ("responses", {"max_output_tokens": 4000}, [3, 3]),
    ):
        context = _prompt(surface, fields, RESERVE, TEXT) + 300
        with pytest.raises((ApiError, ContextTooLong)) as e:
            _generation(MUSE, surface, fields, RESERVE, context, TEXT)
        err = e.value
        assert isinstance(err, ApiError), f"{surface}: {err}"
        assert err.code == "context_length_exceeded"
        assert f"shorten the prompt to leave {ROOM} tokens in the context" in str(err)
        assert _served(surface, fields, err, RESERVE, context, TEXT) == ways
    fields = {"max_completion_tokens": 4000}

    class Masked(StubTokenizer):
        thinking_switch = None

    tok = Masked()
    req = _request("chat", fields, RESERVE, "w1")
    context = len(chat.build_prompt(tok, req)) + 300
    with pytest.raises(ContextTooLong, match="the answer needs 512"):
        _generation(tok, "chat", fields, RESERVE, context, "w1")


def test_a_server_context_that_cannot_hold_the_room_names_its_flags():
    """A server context in which no prompt leaves the room: the refusal
    names the server's flags, not a shorter prompt. Messages has no reserve
    of its own; chat names the reserve as the client's other way; a reserve
    the request set is no flag of the server's. Every way named is served."""
    fields = {"max_tokens": 64}
    prompt = _prompt("messages", fields, RESERVE)
    for context in (512, ROOM):
        err = _no_block(MUSE, "messages", fields, RESERVE, context)
        assert err.code == "context_length_exceeded"
        assert "shorten the prompt" not in str(err)
        lower = context - prompt - (ROOM - 512)
        assert (
            f"give max_tokens at least {ROOM} and start the server with "
            f"--max-context at least {prompt + ROOM} or --min-response-tokens "
            f"at most {lower}" in str(err)
        )
        assert _served("messages", fields, err, RESERVE, context) == [3]
        server = RequestDefaults.resolve(flags={"min_response_tokens": lower})
        gen = _generation(MUSE, "messages", {"max_tokens": ROOM}, server, context)
        assert gen.reasoning.max_tokens == 3
    fields = {"max_completion_tokens": 64}
    err = _no_block(MUSE, "chat", fields, RESERVE, 512)
    assert "--max-context" in str(err)
    assert "(or give min_response_tokens at most 55)" in str(err)
    assert _served("chat", fields, err, RESERVE, 512) == [3, 3]
    own = {"max_completion_tokens": 64, "min_response_tokens": 512}
    err = _no_block(MUSE, "chat", own, DEFAULTS, 512)
    assert "--max-context" in str(err) and "--min-response-tokens" not in str(err)
    assert _served("chat", own, err, DEFAULTS, 512) == [3, 3]


def test_a_server_budget_that_holds_no_block_is_refused_without_a_switch():
    """A server default of 0 is thinking switched off by default, which
    this model cannot do: the refusal names the switch and the effort word,
    each of which lifts it, and a reserve that leaves no block beside it. A
    default of 1 or 2 is lifted by nothing but a bound of the request's
    own, so the hint names the bound."""
    zero = RequestDefaults.resolve(flags={"max_reasoning_tokens": 0})
    for surface, switch, param, ways in (
        (
            "chat",
            "enable_thinking: true",
            "enable_thinking",
            [{"enable_thinking": True}, {"reasoning_effort": "low"}],
        ),
        (
            "messages",
            "thinking: {type: enabled}",
            "thinking",
            [{"thinking": {"type": "enabled"}}, {"thinking": {"type": "adaptive"}}],
        ),
        (
            "responses",
            "enable_thinking: true",
            "reasoning.effort",
            [{"enable_thinking": True}, {"reasoning": {"effort": "low"}}],
        ),
    ):
        err = _no_block(MUSE, surface, {}, zero)
        assert "the server's default switches it off" in str(err)
        assert f"switch it on with {switch}" in str(err) and err.param == param
        # On Messages the word asks for no thinking.
        assert ("effort: low" in str(err)) is (surface != "messages")
        for fields in ways:
            gen = _generation(MUSE, surface, fields, zero)
            assert gen.reasoning.max_tokens is None, fields
    gen = _generation(MUSE, "chat", {"max_reasoning_tokens": 3}, zero)
    assert gen.reasoning.max_tokens == 3
    both = RequestDefaults.resolve(
        flags={"max_reasoning_tokens": 0, "min_response_tokens": 512}
    )
    fields = {"max_completion_tokens": 64}
    err = _no_block(MUSE, "chat", fields, both)
    assert "the server's default switches it off, and the answer's reserve" in str(err)
    switched, _, _ = _follow("chat", {**fields, "enable_thinking": True}, err)
    assert _generation(MUSE, "chat", switched, both).reasoning.max_tokens == 3
    for default in (1, 2):
        d = RequestDefaults.resolve(flags={"max_reasoning_tokens": default})
        for fields in ({}, {"enable_thinking": True}, {"reasoning_effort": "low"}):
            err = _no_block(MUSE, "chat", fields, d)
            assert err.param == "max_reasoning_tokens"
            assert f"the server's default budget of {default} holds none" in str(err)
            assert "give max_reasoning_tokens at least 3" in str(err)
            assert "switch it on" not in str(err) and "effort" not in str(err)
            assert _served("chat", fields, err, d) == [3]


class OpensTheBlock(FakeHF):
    """Muse's template with a generation prompt that opens the block. Two
    spaces, since FakeHF splits words at each: the opener then takes the
    token form the wrapper reads (an empty word, then `to=self`)."""

    GENERATION = "{%- if add_generation_prompt -%}\n    {{- '<|start|>assistant' -}}"

    def __init__(self, specials, template):
        assert template.count(self.GENERATION) == 1
        opened = self.GENERATION.replace("assistant'", "assistant  to=self<|message|>'")
        super().__init__(specials, template.replace(self.GENERATION, opened))


def test_a_default_budget_that_holds_no_block_is_refused_at_start():
    """A default of 1 or 2 is lifted by no switch: every request that names
    no budget would be refused, so the server refuses the default at start,
    as it does one out of range. 0 is thinking off until a request asks. A
    template whose generation prompt opens the block is served, and starts."""

    def refused(tok, value):
        flags = {"max_reasoning_tokens": value}
        try:
            check_default_request(tok, RequestDefaults.resolve(flags=flags))
        except ValueError as e:
            assert f"max_reasoning_tokens={value} (flag)" in str(e)
            return True
        return False

    assert refused(MUSE, 1) and refused(MUSE, 2)
    assert not any(refused(MUSE, value) for value in (None, 0, 3))

    class NoSwitch(Seeding):
        thinking_switch = None

    switched = wrapper(MUSE_SPECIALS, "muse-glimmer-30b")
    switched._thinking_switch = "template"
    for tok in (Seeding(), NoSwitch(), switched):
        assert not refused(tok, 1)
    opens = wrapper(MUSE_SPECIALS, "muse-glimmer-30b", cls=OpensTheBlock)
    for value in (1, 2):
        d = RequestDefaults.resolve(flags={"max_reasoning_tokens": value})
        gen = _generation(opens, "chat", {}, d)
        assert gen.reasoning.seeded and gen.reasoning.max_tokens == value
        assert not refused(opens, value)


def test_the_answer_keeps_its_reserve_after_the_smallest_block():
    """The opener ` to` counts as neither reasoning nor answer, as the
    close's tail does not: generated through the close, the block leaves
    the answer the whole reserve."""
    head = MUSE.encode(" to=self<|message|>", add_special_tokens=False)
    for max_tokens in (ROOM, 600):
        gen = _generation(MUSE, "chat", {"max_completion_tokens": max_tokens}, RESERVE)
        limit, close = gen.reasoning.max_tokens, list(gen.reasoning.close)
        steps = Steps(
            ThinkingBudget(gen.reasoning),
            head + [40] * max_tokens,
            prompt=gen.tokens[-4:],
        )
        out = steps.run(len(head) + limit + len(close) + 2)
        end = next(i for i in range(len(out)) if out[i : i + len(close)] == close)
        assert steps.tracker.reasoning_tokens == limit
        assert max_tokens - (end + len(close)) == 512, max_tokens


def test_a_family_that_can_leave_the_block_out_keeps_a_budget_of_zero():
    """Guards: the refusal is for a family that can neither switch its
    reasoning off nor be kept from the block. A template with a switch
    leaves the block out (a frame family's too), a block the template
    itself opens is closed from the first token, and a tag the model would
    write is masked."""
    words = {"messages": [{"role": "user", "content": "w1"}]}
    req = chat.parse_chat_request({**words, "max_tokens": 64}, "m", RESERVE)
    gen = chat.to_generation_request(Seeding(), req, RESERVE)
    assert gen.reasoning.max_tokens == 0 and not gen.reasoning.seeded
    assert req.template_kwargs["enable_thinking"] is False

    class NoSwitch(Seeding):
        thinking_switch = None

    gen = _generation(NoSwitch(), "chat", {**words, "max_reasoning_tokens": 0})
    assert gen.reasoning.seeded and gen.reasoning.max_tokens == 0
    out = Steps(ThinkingBudget(gen.reasoning), [10, 11, 12]).run(3)
    assert out[: len(gen.reasoning.close)] == list(gen.reasoning.close)

    class Masked(StubTokenizer):
        thinking_switch = None

    for fields, defaults in (
        ({"max_reasoning_tokens": 0}, DEFAULTS),
        ({"max_tokens": 64}, RESERVE),
    ):
        gen = _generation(Masked(), "chat", {**words, **fields}, defaults)
        assert gen.reasoning.max_tokens == 0 and gen.reasoning.mask_opener, fields
        assert not gen.reasoning.seeded

    switched = wrapper(MUSE_SPECIALS, "muse-glimmer-30b")
    switched._thinking_switch = "template"
    for fields, defaults in (
        ({"max_reasoning_tokens": 0}, DEFAULTS),
        ({"max_tokens": 64}, RESERVE),
    ):
        req = chat.parse_chat_request({"messages": HI, **fields}, "m", defaults)
        gen = chat.to_generation_request(switched, req, defaults)
        assert gen.reasoning.max_tokens == 0 and gen.reasoning.frame, fields
        assert req.template_kwargs["enable_thinking"] is False


def test_a_block_the_prompt_opened_is_closed_as_before(monkeypatch):
    """A seeded Muse block bypasses the refusal and closes at a zero budget."""
    head = MUSE.encode(" to=self<|message|>", add_special_tokens=False)
    build = chat.build_prompt
    monkeypatch.setattr(
        chat, "build_prompt", lambda tok, req, frontend=None: build(tok, req) + head
    )
    gen = _generation(MUSE, "chat", {"max_reasoning_tokens": 0})
    assert gen.reasoning.seeded and gen.reasoning.max_tokens == 0
    close = list(gen.reasoning.close)
    out = Steps(ThinkingBudget(gen.reasoning), [10] * 7).run(7)
    assert out[: len(close)] == close


@pytest.mark.parametrize("stops", [None, ["|>~"], [">~"]], ids=["none", "two", "one"])
def test_a_marker_of_a_suppressed_block_is_no_text_before_it(stops):
    """The model ends the head the prompt began: what a stop string holds of
    the next marker is the block's, not the answer's before one."""
    pieces = ["<|channel|>", "analysis", "<|message|>", "<|end|>", "final", "X", "Y"]
    tok = ScriptTokenizer(HARMONY, pieces)
    prompt = tok.ids(["<|start|>", "assistant", "<|channel|>", "analysis"])
    limits = limits_for(tok, prompt, 0)
    wishes = tok.ids(["<|end|>", "<|message|>", *["Y"] * 6, "X"])
    ids = Steps(ThinkingBudget(limits), wishes, len(tok), prompt).run(len(wishes))
    asm = TextAssembler(tok, prompt_tokens=prompt, stop_words=stops)
    evs = tracked_events(limits, ids, finish="length")
    assert "".join(asm.feed(e).content for e in evs) == "X"
    assert [e.token for e, shown in asm.pending_events if shown] == tok.ids(["X"])

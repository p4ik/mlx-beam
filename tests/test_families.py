"""Marker families with a message frame: Harmony (gpt-oss) and Muse (ATEM).

The reasoning, the answer and a tool call all sit behind a label - the
channel or the recipient - and the text assembler routes by what the label
says. The chat templates are the models' own (tests/fixtures/templates)."""

import json
import re
from pathlib import Path

import pytest

from mlx_beam._vendor.mlx_lm import tokenizer_utils as tu
from mlx_beam._vendor.mlx_lm.tool_parsers import atem, harmony
from mlx_beam.api import chat
from mlx_beam.api.reasoning import effort_capability
from mlx_beam.api.text import TextAssembler, ToolCallParser, initial_state
from mlx_beam.engine.thinking import ReasoningLimits, ThinkingBudget
from tests.stub_tokenizer import StubDetokenizer
from tests.test_thinking import Steps
from tests.tracked import limits_for, tracked_events

TEMPLATES = Path(__file__).parent / "fixtures" / "templates"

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
    template = (TEMPLATES / template_name).read_text()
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
    t = wrapper(HARMONY_SPECIALS, "gpt-oss-20b.jinja")
    assert t.think_family == "harmony" and t.tool_parser_type == "harmony"
    assert t.think_start == "<|channel|>" and t.think_end == "<|end|>"
    assert t.think_openers == ("<|channel|>", " to=")
    assert t.think_label_end == "<|message|>"
    assert t.tool_call_via_label and t.tool_call_end == "<|call|>"
    assert t.structural_markers == ("<|start|>assistant", "<|end|>")
    close = t._tokenizer.encode("<|end|><|start|>assistant<|channel|>final<|message|>")
    assert t.think_close_tokens == tuple(close)
    assert t.answer_opener_tokens == tuple(
        t._tokenizer.encode("<|channel|>final<|message|>")
    )
    assert t.frame_start == "<|start|>assistant"
    assert t.has_thinking and t.thinking_switch == "opener"
    assert t.reasoning_label_tokens == tuple(t._tokenizer.encode("analysis"))
    assert t.think_label_end_tokens == tuple(t._tokenizer.encode("<|message|>"))


def test_muse_is_inferred_from_vocab_and_template():
    t = wrapper(MUSE_SPECIALS, "muse-glimmer-30b.jinja")
    assert t.think_family == "muse" and t.tool_parser_type == "atem"
    assert t.think_start == " to=" and t.think_end == "<|eom|>"
    assert t.think_label_end == "<|message|>" and t.think_openers == (" to=",)
    assert t.tool_call_via_label and t.tool_call_end == "</atem:function_calls>"
    # No opener: primed with <|message|> the model keeps reasoning inside
    # the answer, so the family has no switch at all.
    assert t.answer_opener_tokens is None
    assert t.has_thinking and t.thinking_switch is None
    assert t.frame_start == "<|start|>assistant"
    # This vocabulary keeps `to=self` in one token: the opener's token form
    # is the whole pair, no label follows (see MergingHF below).
    assert t.think_start_tokens == tuple(t._tokenizer.encode(" to=self"))
    assert t.reasoning_label_tokens == ()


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
    hf = MergingHF(MUSE_SPECIALS, (TEMPLATES / "muse-glimmer-30b.jinja").read_text())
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
            "think_family",
            "think_start",
            "think_end",
            "think_openers",
            "think_label_end",
            "tool_call_start",
            "tool_call_end",
            "tool_call_via_label",
            "tool_parser",
            "structural_markers",
            "frame_start",
        ):
            setattr(self, name, getattr(wrapped, name))
        family = tu.FAMILY_MARKERS.get(self.think_family, {})
        label = family.get("reasoning_label", "")
        # The frame as the scripts write it: the marker, then the role.
        frame = re.findall(r"<\|[^|]*\|>|[^<]+", self.frame_start or "")
        extras = [w for w in (label, self.think_label_end or "", *frame) if w]
        self._pieces = list(dict.fromkeys([*pieces, "", *extras]))
        self._ids = {w: i for i, w in enumerate(self._pieces)}
        self.eos = self._ids[""]
        self.eos_token_ids = {self.eos}
        self.think_start_tokens = self.encode(self.think_start)
        self.think_end_tokens = self.encode(self.think_end)
        self.think_label_end_tokens = self.encode(self.think_label_end or "")
        self.reasoning_label_tokens = self.encode(label)
        self.think_close_tokens = self.encode(family.get("close", "")) or None
        self.answer_opener_tokens = self.encode(family.get("answer_opener", "")) or None

    @property
    def detokenizer(self):
        return StubDetokenizer(self._pieces)

    def ids(self, pieces):
        return [self._ids[p] for p in pieces]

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


def run(tok, pieces, tools=None, tools_enabled=True, prompt=()):
    asm = TextAssembler(
        tok,
        prompt_tokens=list(prompt),
        tools=tools,
        streaming=False,
        tools_enabled=tools_enabled,
    )
    content = reasoning = ""
    calls = []
    # The events as the engine would build them, the stop token (the `""`
    # piece, an eos) appended: it is never text.
    events = tracked_events(limits_for(tok, list(prompt)), tok.ids(pieces), eos=tok.eos)
    for ev in events:
        d = asm.feed(ev)
        content += d.content
        reasoning += d.reasoning
        calls += d.tool_calls
    return content, reasoning, calls, asm


HARMONY = wrapper(HARMONY_SPECIALS, "gpt-oss-20b.jinja")
MUSE = wrapper(MUSE_SPECIALS, "muse-glimmer-30b.jinja")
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

    # Tools off: the recipient's text is the model's, shown as it is.
    content, _, calls, _ = run(
        ScriptTokenizer(MUSE, pieces), pieces, TOOLS, tools_enabled=False
    )
    assert not calls and content.startswith("<atem:function_calls>")


def test_a_prompt_ending_in_an_answer_head_counts_what_the_budget_booked():
    """A prompt that ends inside the head of the answer's label (Harmony's
    `<|channel|>final` before `<|message|>`) is a seeded block to the
    budget: it counts what follows up to the end marker, and usage reports
    that count - the assembler routes the text as the answer all the same."""
    tok = ScriptTokenizer(
        HARMONY, ["<|channel|>", "final", "<|message|>", "Hello", "<|end|>"]
    )
    prompt = tok.ids(["<|channel|>", "final"])
    assert initial_state(tok, prompt) == ("label", "<|channel|>final")
    assert limits_for(tok, prompt).seeded is True
    content, reasoning, _, asm = run(
        tok, ["<|message|>", "Hello", "<|end|>"], prompt=prompt
    )
    assert content == "Hello" and reasoning == ""
    tracker = ThinkingBudget(limits_for(tok, prompt))
    for t in tok.ids(["<|message|>", "Hello", "<|end|>"]) + [tok.eos]:
        tracker.observe(t, None)
    # `<|message|>` and `Hello`; the end marker leaves the block uncounted.
    assert tracker.reasoning_tokens == 2
    assert asm.reasoning_tokens == 2


def test_muse_limits_carry_the_frame_and_the_head():
    """A vocabulary that merges the opener's tail into the label (Muse's):
    the budget's opener is the token the two forms share (` to`), the
    head runs to `<|message|>`, and every recipient the assembler routes
    as reasoning is one - judged by its text, not by a list of forms."""
    t = wrapper(MUSE_SPECIALS, "muse-glimmer-30b.jinja", cls=MergingHF)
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


def test_parsers_refuse_what_is_not_a_call():
    with pytest.raises(ValueError):
        harmony.parse_tool_call("commentary<|message|>just text")
    with pytest.raises(ValueError):
        harmony.parse_tool_call("commentary to=functions.x<|message|>[1, 2]")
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
    hf.chat_template = (TEMPLATES / "muse-glimmer-30b.jinja").read_text()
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
    assert tok.think_family == "muse" and tok.tool_call_via_label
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
    t = wrapper(HARMONY_SPECIALS, "gpt-oss-20b.jinja")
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


def test_thinking_off_opens_the_answer_in_the_prompt():
    for tok, opener in ((HARMONY, "<|channel|>final<|message|>"),):
        req = chat.parse_chat_request(
            {"messages": [{"role": "user", "content": "hi"}], "enable_thinking": False},
            "m",
        )
        tokens = chat.build_prompt(tok, req)
        tail = tok._tokenizer.encode(opener)
        assert tokens[-len(tail) :] == tail
        assert initial_state(tok, tokens) == ("normal", "")
        on = chat.parse_chat_request(
            {"messages": [{"role": "user", "content": "hi"}]}, "m"
        )
        assert chat.build_prompt(tok, on)[-len(tail) :] != tail
        # With tools on offer the opener stays out: a call needs the channel
        # or recipient it would skip past, so the frame is left to the model.
        with_tools = chat.parse_chat_request(
            {
                "messages": [{"role": "user", "content": "hi"}],
                "enable_thinking": False,
                "tools": TOOLS,
            },
            "m",
        )
        tokens = chat.build_prompt(tok, with_tools)
        assert tokens[-len(tail) :] != tail
        assert initial_state(tok, tokens) == ("frame", "")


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
    # A zero budget on such a model keeps the mask, no re-render, no 400.
    zero = chat.parse_chat_request(
        {"messages": [{"role": "user", "content": "hi"}], "max_reasoning_tokens": 0},
        "m",
    )
    gen = chat.to_generation_request(MUSE, zero)
    assert gen.reasoning is not None and gen.reasoning.max_tokens == 0
    assert zero.template_kwargs.get("enable_thinking") is not False


def _refused(tokenizer, req):
    """The 400 `build_prompt` raises for `req` on `tokenizer`."""
    from mlx_beam.api.errors import ApiError

    with pytest.raises(ApiError) as e:
        chat.build_prompt(tokenizer, req)
    assert e.value.status == 400
    return e.value


def test_the_messages_refusal_names_thinking_budget_tokens():
    """Messages bounds reasoning through thinking.budget_tokens and has no
    effort field: the refusal names that field and no effort word."""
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
    assert "effort" not in str(err)


def test_the_responses_refusal_names_reasoning_effort_and_max_tokens():
    """Responses bounds reasoning through reasoning.effort and
    reasoning.max_tokens: the refusal names those, not the chat fields."""
    from mlx_beam.api import responses

    req = responses.parse_responses_request(
        {"input": "hi", "reasoning": {"effort": "none"}}, "m"
    )
    err = _refused(MUSE, req.chat)
    assert err.param == "reasoning.effort"
    assert "reasoning.effort: low" in str(err)
    assert "reasoning.max_tokens" in str(err)
    assert "reasoning_effort" not in str(err)
    assert "max_reasoning_tokens" not in str(err)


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


def test_thinking_off_with_tools_is_a_zero_budget():
    """Without the opener in the prompt the block is kept out by the
    budget: zero masks the reasoning label behind the shared opener
    (Harmony's `analysis`), the answer's and the tools' channels stay
    open. Without tools the opener does the job and no budget is set.
    Muse refuses thinking off altogether (above)."""
    for tok in (HARMONY,):
        req = chat.parse_chat_request(
            {
                "messages": [{"role": "user", "content": "hi"}],
                "enable_thinking": False,
                "tools": TOOLS,
            },
            "m",
        )
        gen = chat.to_generation_request(tok, req)
        assert gen.reasoning is not None and gen.reasoning.max_tokens == 0
        tracker = ThinkingBudget(gen.reasoning)
        # Harmony: the label after the shared marker.
        label = tuple(getattr(tok, "reasoning_label_tokens", None) or ())[:1]
        assert tracker._block and tracker._cut == tuple(tok.think_start_tokens) + label
        without = chat.parse_chat_request(
            {"messages": [{"role": "user", "content": "hi"}], "enable_thinking": False},
            "m",
        )
        assert chat.to_generation_request(tok, without).reasoning.max_tokens is None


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


def test_responses_errors_name_the_responses_fields():
    """A refused effort word or budget on Responses is reported under the
    field of that surface, not under the chat name it is read into."""
    from mlx_beam.api import responses
    from mlx_beam.api.errors import ApiError

    with pytest.raises(ApiError) as e:
        responses.parse_responses_request(
            {"input": "hi", "reasoning": {"effort": "bogus"}}, "m"
        )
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

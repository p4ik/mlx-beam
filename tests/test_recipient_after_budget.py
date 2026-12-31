"""Behind a spent reasoning budget a model that names the recipient of its
messages does so itself when the request offers tools (gpt-oss, Muse). The real
engine serves a script: what the model writes in each of its messages."""

import json
from dataclasses import dataclass, replace
from types import SimpleNamespace

import mlx.core as mx
import pytest

from mlx_beam import families
from mlx_beam.api import chat, messages, responses
from mlx_beam.api.defaults import RequestDefaults
from mlx_beam.api.errors import ApiError
from mlx_beam.engine import ContextTooLong, Engine, GenerationRequest, core
from mlx_beam.engine.thinking import ThinkingBudget
from mlx_beam.server import Served
from tests.test_continued_answers import ALL as CONTINUED
from tests.test_continued_answers import begun
from tests.test_families import (
    FRAME,
    HARMONY,
    MUSE,
    MUSE_CALL,
    TOOLS,
    EuroScriptTokenizer,
    MarkedScriptTokenizer,
    run,
    steps_over,
)
from tests.test_own_turns import CALL, MUSE_CALLS
from tests.test_quantized_kv import tiny_llama
from tests.test_speculative import OracleProposer, run_speculative
from tests.test_thinking import Steps
from tests.tracked import limits_for, tracked_events

SURFACES = {"chat": chat, "messages": messages, "responses": responses}
THOUGHTS = [f"w{i} " for i in range(20)]
ANSWER = ["Guess", "."]


@dataclass(frozen=True)
class Script:
    """The pieces of one family: its heads, its closes and a call."""

    wrapped: object
    think: tuple[str, ...]
    # The other forms of the head of a block right behind the close.
    more: tuple[tuple[str, ...], ...]
    call: tuple[str, ...]
    end: str
    answer_head: tuple[str, ...]
    eos: tuple[str, ...] = ()
    # Heads of such a block that name a call first.
    misnamed: tuple[tuple[str, ...], ...] = ()

    @property
    def open_close(self):
        return [self.end, *FRAME]

    @property
    def whole_close(self):
        return [*self.open_close, *self.answer_head]

    def tokenizer(self):
        heads = [p for head in (self.think, *self.more, self.answer_head) for p in head]
        extras = ["<hi>", "<tools>", "Look", " here."]
        pieces = [*heads, *self.call, self.end, *FRAME, *THOUGHTS, *ANSWER, *extras]
        return Talker(self.wrapped, pieces, self.eos)


class Talker(MarkedScriptTokenizer):
    """A script with a prompt: one token for the user, one for the tools."""

    thinking_switch = None

    def __init__(self, wrapped, pieces, eos):
        super().__init__(wrapped, pieces)
        self.eos_token_ids = {self.eos, *self.ids(eos)}
        self.get_chat_template = wrapped.get_chat_template

    def apply_chat_template(
        self, messages, add_generation_prompt=True, tokenize=True, tools=None, **kw
    ):
        ids = self.ids(["<hi>", *["<tools>"] * bool(tools)])
        ids += self.ids(FRAME) * add_generation_prompt
        return ids if tokenize else self.decode(ids) + json.dumps(tools)


MESSAGE = "<|message|>"
NAMES_A_CALL = ("<|channel|>", "comment", "ary", " to=", "functions", ".get_weather")
FAMILIES = {
    "harmony": Script(
        HARMONY,
        think=("<|channel|>", "analysis", MESSAGE),
        more=(
            ("<|channel|>", " analysis", MESSAGE),
            ("<|channel|>", "comment", "ary", MESSAGE),
            ("<|channel|>", "comment", "ary", "<|constrain|>", "json", MESSAGE),
            ("<|channel|>", "comment", "ary", "<|channel|>", "analysis", MESSAGE),
        ),
        misnamed=((*NAMES_A_CALL, "<|channel|>", "analysis", MESSAGE),),
        call=(
            *(*NAMES_A_CALL, "<|constrain|>", "json", MESSAGE),
            *('{"city":', ' "Oslo"}', "<|call|>"),
        ),
        end="<|end|>",
        answer_head=("<|channel|>", "final", MESSAGE),
        eos=("<|call|>",),
    ),
    "muse": Script(
        MUSE,
        think=(" to", "=self", MESSAGE),
        more=((" to", "=", "self", MESSAGE), (" to", "=", " ", "self", MESSAGE)),
        call=(" to", "=get", "_weather", MESSAGE, MUSE_CALL),
        end="<|eom|>",
        answer_head=(" to", "=user", MESSAGE),
    ),
}
ONLY_HARMONY = [name for name in FAMILIES if name == "harmony"]
ONLY_MUSE = [name for name in FAMILIES if name == "muse"]
BUDGET = 6


def written_by(tok, prompt, script):
    """The model as a logits processor: message by message what `script` says,
    and an answer below a head it did not write."""
    frame, wanted = tok.ids(FRAME), [tok.ids(message) for message in script]
    answer, message = [*tok.ids(ANSWER), tok.eos], tok.ids([MESSAGE])[0]

    def next_token(written):
        ends = [i for i in range(2, len(written) + 1) if written[i - 2 : i] == frame]
        said = written[ends[-1] :] if ends else written
        wish = [*wanted[len(ends)], tok.eos] if len(ends) < len(wanted) else []
        if said == wish[: len(said)] and len(said) < len(wish):
            return wish[len(said)]
        if message not in said:
            return tok.eos
        body = len(said) - said.index(message) - 1
        return answer[min(body, len(ANSWER))]

    def processor(context, logits):
        token = next_token(context.tolist()[len(prompt) :])
        hot = mx.where(mx.arange(logits.shape[-1]) == token, 9.0, 0.0)
        return mx.broadcast_to(hot, logits.shape).astype(logits.dtype)

    return processor


@pytest.fixture(scope="module")
def engine():
    with Engine(tiny_llama()) as engine:
        yield engine


def body_for(surface, tools=True, budget=BUDGET, limit=60, **fields):
    function = TOOLS[0]["function"]
    if surface == "messages":
        tool = {"name": function["name"], "input_schema": function["parameters"]}
        thinking = {"type": "enabled", "budget_tokens": budget}
        turn = [{"role": "user", "content": "hi"}]
        body = {"messages": turn, "max_tokens": limit, "thinking": thinking}
    elif surface == "chat":
        tool = TOOLS[0]
        turn = [{"role": "user", "content": "hi"}]
        body = {"messages": turn, "max_completion_tokens": limit}
    else:
        tool = {"type": "function", **function}
        body = {"input": "hi", "max_output_tokens": limit}
    if surface != "messages":
        body["max_reasoning_tokens"] = budget
    return {**body, **({"tools": [tool]} if tools else {}), **fields}


def responder_of(surface):
    return {
        "chat": chat.ChatResponder,
        "messages": messages.MessagesResponder,
        "responses": responses.ResponsesResponder,
    }[surface]


def parts_of(surface, out):
    """(text, reasoning, calls) of a whole response."""
    text, reasoning, calls = "", "", []
    if surface == "chat":
        said = out["choices"][0]["message"]
        calls = [c["function"] for c in said.get("tool_calls", ())]
        calls = [(c["name"], json.loads(c["arguments"])) for c in calls]
        return said["content"] or "", said.get("reasoning", ""), calls
    for part in out.get("content") or out["output"]:
        if part["type"] in ("tool_use", "function_call"):
            given = part.get("input") or json.loads(part["arguments"])
            calls.append((part["name"], given))
        elif part["type"] in ("thinking", "reasoning"):
            parts = part.get("content") or [{"text": part.get("thinking")}]
            reasoning += "".join(p["text"] for p in parts)
        else:
            parts = part.get("content") or [part]
            text += "".join(p["text"] for p in parts)
    return text, reasoning, calls


class Reply:
    """One request served: the events, and what the client gets of them."""

    def __init__(self, monkeypatch, engine, family, script, surface="chat", **fields):
        module = SURFACES[surface]
        parse = {
            "chat": chat.parse_chat_request,
            "messages": messages.parse_messages_request,
            "responses": responses.parse_responses_request,
        }[surface]
        self.surface, self.tok = surface, FAMILIES[family].tokenizer()
        body = body_for(surface, **fields)
        self.req = parse(body, "m")
        self.gen = module.to_generation_request(self.tok, self.req)
        model = written_by(self.tok, self.gen.tokens, script)
        monkeypatch.setattr(core, "_logits_processors", lambda sampling: [model])
        self.events = list(engine.submit(self.gen))
        self.responder = responder_of(surface)
        pieces = [self.tok.decode([e.token]) for e in self.events]
        self.pieces = pieces[:-1] if pieces[-1] == "" else pieces
        self.forced = "".join(
            self.tok.decode([e.token]) for e in self.events if e.forced
        )

    def whole(self):
        return self.responder(self.tok, self.req, self.gen.tokens).complete(
            self.events, 0
        )

    def said(self, stream):
        """(text, reasoning, calls) as the client puts them together."""
        if not stream:
            return parts_of(self.surface, self.whole())
        text, reasoning, names, given = "", "", [], []
        for c in self.responder(self.tok, self.req, self.gen.tokens).stream(
            self.events, 0
        ):
            if self.surface == "chat":
                delta = c["choices"][0]["delta"] if c["choices"] else {}
                text += delta.get("content") or ""
                reasoning += delta.get("reasoning") or ""
                for call in delta.get("tool_calls", ()):
                    names.append(call["function"]["name"])
                    given.append(call["function"]["arguments"])
            elif self.surface == "messages":
                block, delta = c.get("content_block", {}), c.get("delta", {})
                if block.get("type") == "tool_use":
                    names.append(block["name"])
                    given.append("")
                text += delta.get("text") or ""
                reasoning += delta.get("thinking") or ""
                if "partial_json" in delta:
                    given[-1] += delta["partial_json"]
            elif c["type"] == "response.output_text.delta":
                text += c["delta"]
            elif c["type"].startswith("response.reasoning") and "delta" in c:
                reasoning += c["delta"]
            elif c["type"] == "response.output_item.done":
                if c["item"]["type"] == "function_call":
                    names.append(c["item"]["name"])
                    given.append(c["item"]["arguments"])
        return text, reasoning, list(zip(names, map(json.loads, given), strict=True))


OSLO = [("get_weather", {"city": "Oslo"})]


def thoughts(family, budget=BUDGET):
    """What fits a budget behind the first head; Muse's opener counts nothing."""
    head = len(FAMILIES[family].think) - (family == "muse")
    return THOUGHTS[: budget - head]


@pytest.mark.parametrize("stream", [False, True], ids=["whole", "stream"])
@pytest.mark.parametrize("surface", SURFACES)
@pytest.mark.parametrize("family", FAMILIES)
def test_the_model_calls_a_tool_behind_a_spent_budget(
    family, surface, stream, engine, monkeypatch
):
    kind = FAMILIES[family]
    script = [[*kind.think, *THOUGHTS], kind.call]
    reply = Reply(monkeypatch, engine, family, script, surface)
    assert reply.said(stream) == ("", "".join(thoughts(family)), OSLO)
    assert reply.forced == "".join(kind.open_close)


@pytest.mark.parametrize("surface", SURFACES)
@pytest.mark.parametrize("family", FAMILIES)
def test_a_block_right_behind_the_close_is_closed_empty(
    family, surface, engine, monkeypatch
):
    """In each form of its head; then beam opens the answer, as without tools."""
    kind = FAMILIES[family]
    for head in (kind.think, *kind.more, *kind.misnamed):
        script = [[*kind.think, *THOUGHTS], [*head, *THOUGHTS]]
        reply = Reply(monkeypatch, engine, family, script, surface)
        first = [*kind.think, *thoughts(family)]
        behind = [*kind.open_close, *head, *kind.whole_close, *ANSWER]
        assert reply.pieces == [*first, *behind], head
        assert reply.forced == "".join([*kind.open_close, *kind.whole_close])
        for stream in (False, True):
            said = reply.said(stream)
            assert said == ("Guess.", "".join(thoughts(family)), []), head
        assert sum(e.reasoning_counted for e in reply.events) == BUDGET


@pytest.mark.parametrize("family", ONLY_MUSE)
def test_a_block_behind_one_that_did_not_fit_is_closed_empty_too(
    family, engine, monkeypatch
):
    """The first head is longer than the budget and counts nothing, so there is
    room for the second one: the budget is spent all the same."""
    kind, budget = FAMILIES[family], 3
    longest = kind.more[-1]
    script = [[*longest, *THOUGHTS], [*kind.think, *THOUGHTS]]
    reply = Reply(monkeypatch, engine, family, script, budget=budget)
    behind = [*kind.open_close, *kind.think, *kind.whole_close, *ANSWER]
    assert reply.pieces == [*longest, *behind]
    assert reply.said(False) == ("Guess.", "", [])


@pytest.mark.parametrize("behind", ["call", "block"])
@pytest.mark.parametrize("family", ONLY_HARMONY)
def test_the_close_that_waited_for_a_character_leaves_the_head_too(family, behind):
    """The budget runs out behind the first byte of a euro sign: the two others
    come first, over the budget."""
    kind = FAMILIES[family]
    first = [*kind.think, "w0 ", "w1 ", "<E2>", "<82>", "<AC>"]
    then = kind.call if behind == "call" else [*kind.think, *kind.whole_close, *ANSWER]
    script = [*first, *kind.open_close, *then]
    tok = EuroScriptTokenizer(kind.wrapped, [*script, *kind.whole_close])
    prompt = tok.ids(FRAME)
    limits = limits_for(tok, prompt, BUDGET, tools=True)
    tracker, steps = steps_over(tok, limits, script, prompt[-1:])
    assert steps.out == tok.ids(script)
    assert tracker.reasoning_tokens == BUDGET + 2
    text, reasoning, calls, _ = run(tok, script, TOOLS, prompt=prompt, limits=limits)
    assert (text, reasoning) == ("" if calls else "Guess.", "w0 w1 \u20ac")
    assert len(calls) == (behind == "call")


@pytest.mark.parametrize("family", FAMILIES)
def test_the_answer_s_head_may_be_the_model_s_own(family, engine, monkeypatch):
    kind = FAMILIES[family]
    script = [[*kind.think, *THOUGHTS], [*kind.answer_head, *ANSWER]]
    reply = Reply(monkeypatch, engine, family, script)
    assert reply.said(False) == ("Guess.", "".join(thoughts(family)), [])
    assert reply.forced == "".join(kind.open_close)


@pytest.mark.parametrize("family", ONLY_HARMONY)
@pytest.mark.parametrize(
    "head",
    [
        ("<|channel|>", "comment", "ary", " to=", "user", MESSAGE),
        (" to=", "user", "<|channel|>", "comment", "ary", MESSAGE),
    ],
    ids=["behind the channel", "before it"],
)
def test_commentary_with_a_reader_behind_the_close_is_text(
    head, family, engine, monkeypatch
):
    """It has a recipient."""
    kind = replace(FAMILIES[family], more=(head,))
    monkeypatch.setitem(FAMILIES, family, kind)
    script = [[*kind.think, *THOUGHTS], [*head, "Look", " here."]]
    reply = Reply(monkeypatch, engine, family, script)
    assert reply.said(False)[0] == "Look here."
    assert reply.forced == "".join(kind.open_close)


@pytest.mark.parametrize("family", ONLY_HARMONY)
@pytest.mark.parametrize(
    "head",
    [
        (*NAMES_A_CALL[3:], *NAMES_A_CALL[:3]),
        (*NAMES_A_CALL, *NAMES_A_CALL[:3]),
        ("<|channel|>", "analysis", *NAMES_A_CALL[3:]),
    ],
    ids=["before its channel", "before another channel", "on the reasoning's"],
)
def test_a_call_named_in_another_place_behind_the_close_is_a_call(
    head, family, engine, monkeypatch
):
    call = (*head, MESSAGE, '{"city":', ' "Oslo"}', "<|call|>")
    kind = replace(FAMILIES[family], call=call)
    monkeypatch.setitem(FAMILIES, family, kind)
    reply = Reply(monkeypatch, engine, family, [[*kind.think, *THOUGHTS], call])
    assert reply.said(False) == ("", "".join(thoughts(family)), OSLO)


@pytest.mark.parametrize("stream", [False, True], ids=["whole", "stream"])
@pytest.mark.parametrize("surface", SURFACES)
@pytest.mark.parametrize("budget", [5, BUDGET, 40], ids=["just", "one-left", "room"])
@pytest.mark.parametrize("family", ONLY_HARMONY)
def test_text_before_a_call_is_text_where_the_model_ended_its_block(
    family, budget, surface, stream, engine, monkeypatch
):
    """Harmony's preamble, also with a budget the block has spent."""
    kind = FAMILIES[family]
    preamble = ["<|channel|>", "comment", "ary", MESSAGE, "Look", " here."]
    script = [
        [*kind.think, "w0 ", *kind.open_close],
        [*preamble, *kind.open_close],
        kind.call,
    ]
    reply = Reply(monkeypatch, engine, family, script, surface, budget=budget)
    assert reply.said(stream) == ("Look here.", "w0 ", OSLO)
    assert reply.forced == ""


@pytest.mark.parametrize("stream", [False, True], ids=["whole", "stream"])
@pytest.mark.parametrize("surface", SURFACES)
@pytest.mark.parametrize("family", ONLY_MUSE)
def test_a_note_of_muse_behind_the_close_is_text(
    family, surface, stream, engine, monkeypatch
):
    """Its reasoning has a name of its own. A block behind the note is not right
    behind the close: closed at once too, it leaves the next head to the model."""
    note = [" to", "=", "comment", "ary", MESSAGE, "Look", " here."]
    kind = replace(FAMILIES[family], more=(tuple(note),))
    monkeypatch.setitem(FAMILIES, family, kind)
    script = [
        [*kind.think, *THOUGHTS],
        [*note, *kind.open_close],
        [*kind.think, *THOUGHTS],
        kind.call,
    ]
    reply = Reply(monkeypatch, engine, family, script, surface)
    assert reply.said(stream) == ("Look here.", "".join(thoughts(family)), OSLO)
    assert reply.forced == "".join(kind.open_close * 2)


@pytest.mark.parametrize("surface", SURFACES)
@pytest.mark.parametrize("way", ["no tools", "none"])
@pytest.mark.parametrize("family", FAMILIES)
def test_without_tools_the_close_opens_the_answer(
    family, way, surface, engine, monkeypatch
):
    kind = FAMILIES[family]
    choice = {"type": "none"} if surface == "messages" else "none"
    fields = {"tools": False} if way == "no tools" else {"tool_choice": choice}
    script = [[*kind.think, *THOUGHTS], kind.call]
    reply = Reply(monkeypatch, engine, family, script, surface, **fields)
    first = [*kind.think, *thoughts(family)]
    assert reply.pieces == [*first, *kind.whole_close, *ANSWER]
    assert reply.said(False) == ("Guess.", "".join(thoughts(family)), [])


@pytest.mark.parametrize("api", ["chat", "messages"])
@pytest.mark.parametrize(
    "name, end, think, again, call",
    [
        (
            *("gpt-oss", "<|end|>", "<|channel|>analysis<|message|>"),
            *("<|channel|>commentary<|message|>", CALL),
        ),
        (
            *("muse 1.5", "<|eom|>", " to=self<|message|>"),
            *(" to=self<|message|>", MUSE_CALLS),
        ),
    ],
    ids=["harmony", "muse"],
)
def test_an_answer_that_the_client_begins_goes_on_to_a_call(
    name, end, think, again, call, api
):
    """The model thinks in a message behind that text until the budget is spent:
    then it names the recipient, or a second block of it is closed empty."""
    tok, budget = CONTINUED[name], 24
    fields = {"max_reasoning_tokens": budget}
    if api == "messages":
        fields = {"thinking": {"type": "enabled", "budget_tokens": budget}}
    req, prompt = begun(tok, api, "I look", {**fields, "max_tokens": 900})
    limits = SURFACES[api].to_generation_request(tok, req).reasoning
    assert limits.max_tokens == budget and not limits.head_to_come
    close = end + "<|start|>assistant"
    free = "x" * (budget - len(tok.encode(think)) + (name != "gpt-oss") * len(" to"))
    whole = tok.decode(tok.think_close_tokens)
    for behind in (call, again + whole + "So."):
        written = tok.encode(" it up." + close + think + free + close + behind)
        steps = Steps(ThinkingBudget(limits), written, len(tok), prompt[-1:])
        assert tok.decode(steps.run(len(written))) == tok.decode(written)
        eos = (
            [] if written[-1] in tok.eos_token_ids else [next(iter(tok.eos_token_ids))]
        )
        events = tracked_events(limits, [*written, *eos], eos=None)
        out = responder_of(api)(tok, req, prompt).complete(iter(events), 0)
        said, thought, calls = parts_of(api, out)
        assert (thought, calls) == (free, OSLO if behind == call else [])
        assert said.replace("\n", "") == " it up." + "So." * (behind != call)


@pytest.mark.parametrize("surface", SURFACES)
@pytest.mark.parametrize("choice", ["required", "one"])
def test_a_choice_that_forces_a_call_is_refused(surface, choice):
    one = {"type": "function", "function": {"name": "get_weather"}}
    if surface == "messages":
        one = {"type": "tool", "name": "get_weather"}
        choice = {"type": "any"} if choice == "required" else one
    elif surface == "responses":
        one = {"type": "function", "name": "get_weather"}
    parse = {
        "chat": chat.parse_chat_request,
        "messages": messages.parse_messages_request,
        "responses": responses.parse_responses_request,
    }[surface]
    body = body_for(surface, tool_choice=one if choice == "one" else choice)
    with pytest.raises(ApiError) as e:
        parse(body, "m")
    assert e.value.status == 400 and e.value.param == "tool_choice"


def flags(events):
    names = "token forced suppressed reasoning_counted thinking_truncated finish_reason"
    return [tuple(getattr(e, n) for n in names.split()) for e in events]


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("behind", ["call", "block", "answer", "no recipient"])
def test_drafts_change_nothing_behind_the_close(family, behind, engine, monkeypatch):
    kind = FAMILIES[family]
    second = {
        "call": kind.call,
        "block": [*kind.think, *THOUGHTS],
        "answer": [*kind.answer_head, *THOUGHTS],
        "no recipient": [MESSAGE, *THOUGHTS],
    }[behind]
    script, budget = [[*kind.think, *THOUGHTS], second], 12
    plain = Reply(monkeypatch, engine, family, script, budget=budget)
    monkeypatch.undo()
    oracle = OracleProposer(lambda call: 3)
    with run_speculative(tiny_llama(), oracle) as drafting:
        drafting.speculator.regulator.fixed = 3
        accepted = drafting.speculator.accepted
        oracle.start([e.token for e in plain.events])
        drafted = Reply(monkeypatch, drafting, family, script, budget=budget)
        accepted = drafting.speculator.accepted - accepted
    assert flags(drafted.events) == flags(plain.events)
    assert plain.forced.startswith("".join(kind.open_close))
    assert drafted.said(False) == plain.said(False)
    assert plain.said(False)[2] == (OSLO if behind == "call" else [])
    # In the first block, and in the answer the model writes itself.
    assert accepted >= (18 if behind in ("answer", "no recipient") else 3)


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("behind", ["call", "block"])
def test_usage_and_log_probabilities_behind_the_close(
    family, behind, engine, monkeypatch
):
    kind = FAMILIES[family]
    second = kind.call if behind == "call" else [*kind.think, *THOUGHTS]
    script = [[*kind.think, *THOUGHTS], second]
    reply = Reply(monkeypatch, engine, family, script, logprobs=True)
    out = reply.whole()
    first = [*kind.think, *thoughts(family), *kind.open_close]
    behind_it = [*second, ""] if family == "muse" else second
    if behind == "block":
        behind_it = [*kind.think, *kind.whole_close, *ANSWER, ""]
    details = out["usage"]["completion_tokens_details"]
    assert out["usage"]["completion_tokens"] == len([*first, *behind_it])
    assert details["reasoning_tokens"] == BUDGET and details["thinking_truncated"]
    listed = [c["token"] for c in out["choices"][0]["logprobs"]["content"]]
    assert listed == ([] if behind == "call" else ANSWER)


@pytest.mark.parametrize("surface", SURFACES)
@pytest.mark.parametrize("family", FAMILIES)
def test_a_limit_in_the_head_behind_the_close_shows_nothing_of_it(
    family, surface, engine, monkeypatch
):
    """Cut behind each token from the close to the answer. Only the head of a
    call that has its tool's name is text, as at every other place."""
    kind = FAMILIES[family]
    first = len([*kind.think, *thoughts(family)])
    for head in (kind.think, *kind.more, kind.answer_head):
        script = [[*kind.think, *THOUGHTS], [*head, *THOUGHTS]]
        is_block = head != kind.answer_head
        behind = [*kind.open_close, *head, *(kind.whole_close if is_block else [])]
        for cut in range(1, len(behind) + 1):
            limit = first + cut
            reply = Reply(monkeypatch, engine, family, script, surface, limit=limit)
            assert reply.pieces[first:] == behind[:cut], (head, cut)
            for stream in (False, True):
                said = reply.said(stream)
                assert said == ("", "".join(thoughts(family)), []), (head, cut)
    named = [kind.call[: i + 1] for i, p in enumerate(kind.call) if "weather" in p][0]
    limit = first + len([*kind.open_close, *named])
    script = [[*kind.think, *THOUGHTS], kind.call]
    reply = Reply(monkeypatch, engine, family, script, surface, limit=limit)
    assert reply.said(False)[0] == "".join(named)


@pytest.mark.parametrize("surface", SURFACES)
@pytest.mark.parametrize("family", FAMILIES)
def test_the_answer_keeps_its_reserve_behind_a_second_block(
    family, surface, engine, monkeypatch
):
    """With the usual head of that block, the longer one of gpt-oss's two channels.
    With tools the budget is smaller by what it costs. A longer head, such as one
    that names a call first, takes its extra tokens from the reserve."""
    kind, reserve, limit = FAMILIES[family], 20, 60
    defaults = RequestDefaults.resolve(flags={"min_response_tokens": reserve})
    module, tok = SURFACES[surface], kind.tokenizer()
    parse = {
        "chat": chat.parse_chat_request,
        "messages": messages.parse_messages_request,
        "responses": responses.parse_responses_request,
    }[surface]
    budgets = {}
    for tools in (True, False):
        body = body_for(surface, tools=tools, budget=99, limit=limit)
        gen = module.to_generation_request(tok, parse(body, "m", defaults), defaults)
        budgets[tools] = gen.reasoning.max_tokens
        assert engine.admit(gen) == (limit, budgets[tools])
        usual = {"harmony": kind.more[1], "muse": kind.think}[family]
        wishes = [*kind.think, *THOUGHTS, *THOUGHTS]
        head = len(kind.think) - (family == "muse")
        used = [*kind.think, *wishes[3 : 3 + budgets[tools] - head]]
        close = kind.open_close if tools else kind.whole_close
        behind = [*close, *usual, *kind.whole_close] if tools else close
        script = [*used, *behind, *["w0 "] * limit]
        tracker, steps = steps_over(tok, gen.reasoning, script[:limit], gen.tokens[-1:])
        written = [tok.decode([t]) for t in steps.out]
        assert written[: len(used) + len(behind)] == [*used, *behind]
        assert not any(steps.forced[len(used) + len(behind) :])
        assert limit - len(used) - len(behind) == reserve
        assert tracker.reasoning_tokens == budgets[tools]
    assert budgets[True] < budgets[False]


@pytest.mark.parametrize("family", FAMILIES)
def test_a_block_the_prompt_opened_leaves_the_head_to_the_model_too(family, engine):
    """The reserve holds behind a second block with the usual head. Without a
    reserve, the least is what the answer's head needs, whoever writes it."""
    kind = FAMILIES[family]
    tok = kind.tokenizer()
    prompt = tok.ids([*FRAME, *kind.think])
    limits = limits_for(tok, prompt, 0, tools=True)
    script = [*kind.open_close, *kind.call]
    _, steps = steps_over(tok, limits, script, prompt[-1:])
    assert [tok.decode([t]) for t in steps.out] == script
    usual = {"harmony": kind.more[1], "muse": kind.think}[family]
    most = len([*kind.open_close, *usual, *kind.whole_close])

    def admitted(limit, reserve):
        request = GenerationRequest(
            prompt, max_tokens=limit, reasoning=limits, min_response_tokens=reserve
        )
        try:
            return engine.admit(request) == (limit, 0)
        except ContextTooLong:
            return False

    assert admitted(most + 7, 7) and not admitted(most + 6, 7)
    least = len(kind.whole_close)
    assert admitted(least, 0) and not admitted(least - 1, 0)


@pytest.mark.parametrize("family", FAMILIES)
def test_the_smallest_budget_is_the_same_with_tools(family, engine, monkeypatch):
    kind = FAMILIES[family]
    least = {"harmony": 4, "muse": 3}[family]
    for tools in (True, False):
        with pytest.raises(ApiError, match=f"at least {least}"):
            tok = kind.tokenizer()
            body = body_for("chat", tools=tools, budget=least - 1)
            chat.to_generation_request(tok, chat.parse_chat_request(body, "m"))
    script = [[*kind.think, *THOUGHTS], kind.call]
    reply = Reply(monkeypatch, engine, family, script, budget=least)
    assert reply.said(False) == ("", "w0 ", OSLO)


@pytest.mark.parametrize("family", ONLY_HARMONY)
def test_the_reasoning_channel_is_open_right_behind_the_forced_close_only(family):
    """Everywhere else a spent budget keeps the model from it, as without tools."""
    kind = FAMILIES[family]
    tok = kind.tokenizer()
    limits = limits_for(tok, tok.ids(FRAME), 4, tools=True)
    analysis = tok.ids(["analysis"])[0]
    for written, is_open in (
        ([*kind.think, "w0 ", *kind.open_close, "<|channel|>"], True),
        ([*kind.think, "w0 ", *kind.open_close, " to=", "<|channel|>"], False),
        ([*kind.think, *kind.open_close, "<|channel|>"], False),
        # The message right behind the close had no head, this is the next one.
        (
            [*kind.think, "w0 ", *kind.open_close, "Look", *FRAME, "<|channel|>"],
            False,
        ),
    ):
        tracker = ThinkingBudget(limits)
        ids = tok.ids(written)
        for token in ids[:-1]:
            tracker.observe(token, None)
        logits = tracker(mx.array(ids), mx.zeros((1, len(tok))))
        assert (float(logits[0, analysis]) == 0.0) is is_open, written


def test_every_recipe_that_leaves_the_head_to_the_model_can_do_so():
    """What the fields need to have an effect: without it they have none, and
    nothing says so."""
    recipes = [vars(f.markers) for f in families._FAMILIES if f.markers]
    chooses = [m for m in recipes if m.get("close_before_recipient")]
    assert chooses
    for m in chooses:
        close = m["close_before_recipient"]
        # A label says what the next head opens, and the frame stands before it.
        assert m["label_end"] and m["frame"], m["name"]
        assert close.startswith(m["end"]) and close.endswith(m["frame"]), m["name"]
        assert m["forced_close"].startswith(close), m["name"]
    for m in recipes:
        if behind := m.get("reasoning_behind_close"):
            assert m in chooses and m["label_names"] == "channel", m["name"]
            assert not {m["reasoning_label"], m["answer_label"]} & set(behind)


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("family", FAMILIES)
def test_a_message_without_a_channel_or_recipient_is_the_answer(
    family, stream, engine, monkeypatch
):
    reply = Reply(monkeypatch, engine, family, [[MESSAGE, *THOUGHTS]])
    text, reasoning, calls = reply.said(stream)
    assert text.startswith("".join(THOUGHTS)) and not reasoning and not calls


@pytest.mark.parametrize("family", FAMILIES)
def test_health_names_both_closes(family):
    kind = FAMILIES[family]
    tok = kind.tokenizer()
    served = SimpleNamespace(tokenizer=tok, defaults=RequestDefaults())
    shown = Served.reasoning_markers(served)
    assert shown["close_tokens"] == tok.ids(kind.whole_close)
    assert shown.get("close_tokens_with_tools") == tok.ids(kind.open_close)

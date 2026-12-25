"""A marker counts where its control token stands as one; what else the model
writes of it, or about it, is text. Budget and text agree on which is which."""

import pytest

from mlx_beam.api.text import TextAssembler, route_label
from mlx_beam.engine.thinking import ThinkingBudget
from tests.test_families import TOOLS
from tests.test_own_turns import CALL, NOTE, ON, WHY
from tests.test_stop_strings import FAMILIES, JSON_CALL
from tests.tracked import limits_for, tracked_events

QUOTES = "Write `<think>` first and `</think>` last. Done."
PROMPT = {"think": "<think>\n", "gemma": "<|turn>model\n"}


def spelled(tok, text):
    """`text` from ordinary tokens alone, one for each character."""
    return [t for char in text for t in tok.encode(char)]


def read(family, written, *, budget=None, tools=TOOLS, route=True):
    """Reasoning, content, calls and the reasoning tokens, `written` being text
    with its control tokens or the ids."""
    tok = FAMILIES[family]
    prompt = tok.encode(PROMPT.get(family, "<|start|>assistant"))
    ids = tok.encode(written) if isinstance(written, str) else written
    limits = limits_for(tok, prompt, budget, tools=bool(tools))
    tracker = ThinkingBudget(limits)
    asm = TextAssembler(
        tok,
        prompt_tokens=prompt,
        tools=tools,
        tools_enabled=bool(tools),
        route_thinking=route,
    )
    end = next(iter(tok.eos_token_ids))
    evs = tracked_events(limits, ids, eos=end, tracker=tracker)
    deltas = [asm.feed(e) for e in evs]
    assert not any(e.forced for e in evs)
    return (
        "".join(d.reasoning for d in deltas),
        "".join(d.content for d in deltas),
        [c["function"]["name"] for d in deltas for c in d.tool_calls],
        asm.reasoning_tokens,
    )


@pytest.mark.parametrize("route", [True, False], ids=["routed", "inline"])
def test_a_model_that_writes_about_its_markers_is_quoted(route):
    """As the authors' parsers read it: the block stands ahead of the answer."""
    reasoning, content, _, counted = read(
        "think", "Plan.</think>\n\n" + QUOTES, route=route
    )
    if route:
        assert (reasoning, content) == ("Plan.", "\n\n" + QUOTES)
    else:
        assert content == "<think>\nPlan.</think>\n\n" + QUOTES
    assert counted == len("Plan.")


def test_a_quoted_opener_starts_no_budget():
    """Else the answer would be closed as a block in the middle."""
    tok = FAMILIES["think"]
    limits = limits_for(tok, tok.encode("<think>\n"), 12)
    tracker = ThinkingBudget(limits)
    for token in tok.encode("Plan.</think>\n\n" + QUOTES + " " + QUOTES * 3):
        tracker.observe(token, None)
        assert not tracker.last_forced
    assert tracker.reasoning_tokens == len("Plan.") and not tracker.thinking_truncated
    # Drafts need not stop at it either.
    [opener] = tok.encode("<think>")
    assert not tracker.may_open(opener)


def test_a_block_can_open_behind_white_space():
    """Also a second one that the model opens at once."""
    written = "\n</think>\n\n<think>Again.</think>\nYes."
    assert read("think", written)[:2] == ("\nAgain.", "\n\n\nYes.")
    # Nor is an end marker that ends nothing the beginning of the answer.
    got = read("think", "</think></think><think>Again.</think>Yes.")
    assert got[:2] == ("Again.", "Yes.") and got[3] > len("Again.")


def test_the_end_of_a_block_that_a_call_ended_is_no_text():
    call = f"<tool_call>{JSON_CALL}</tool_call>"
    got = read("think", f"Plan.{call}</think>Yes. A `</think>` ends it.")
    assert got[:3] == ("Plan.", "Yes. A `</think>` ends it.", ["get_weather"])
    # A call behind the block leaves no end to come.
    got = read("think", f"Plan.</think>I look.{call}A `</think>` ends it.")
    assert got[:2] == ("Plan.", "I look.A `</think>` ends it.")


@pytest.mark.parametrize("arguments", ['{"city": "Oslo"}', '{"city": 5}', "no JSON"])
def test_a_block_can_open_behind_a_call(arguments):
    """The model thinks about its next step. For the budget too, which does not
    know whether the call went out as one."""
    call = f'<tool_call>{{"name": "get_weather", "arguments": {arguments}}}</tool_call>'
    written = f"Plan.</think>I look.{call}\n<think>Hm.</think>\nYes."
    reasoning, content, _, counted = read("think", written)
    assert reasoning == "Plan.Hm." and content.endswith("\n\nYes.")
    assert "<think>" not in content and counted > len("Plan.")
    # Also when the call ended the block in front of it.
    got = read("think", f"Plan.{call}<think>Hm.</think>Yes.")
    assert got[0] == "Plan.Hm." and got[3] == counted
    # An end marker without a block is no text there.
    got = read("think", f"Plan.</think>{call}</think>\nYes.")
    assert got[1].endswith("\nYes.") and "</think>" not in got[1]
    # The next visible text ends that: a marker behind it is text.
    quoted = "Use `<think>` and `</think>`."
    got = read("think", f"Plan.</think>{call}\n{quoted} <think>")
    assert got[0] == "Plan." and got[1].endswith(f"\n{quoted} <think>")
    assert got[3] == len("Plan.")


def test_a_run_of_drafts_ends_where_a_block_can_open():
    """A call can end in the run, so with tools the answer's text does not say
    that none opens."""
    tok = FAMILIES["think"]
    [opener] = tok.encode("<think>")
    for tools in (True, False):
        limits = limits_for(tok, tok.encode("<think>"), 50, tools=tools)
        tracker = ThinkingBudget(limits)
        for token in tok.encode("Hm.</think>Yes."):
            tracker.observe(token, None)
        assert tracker.may_open(opener) == tools


def test_a_marker_in_a_call_opens_no_block_for_the_budget():
    call = f"<tool_call>{JSON_CALL.replace('Oslo', '<think>Oslo')}</tool_call>"
    got = read("think", f"Plan.</think>{call}Yes.")
    assert got == ("Plan.", "Yes.", ["get_weather"], len("Plan."))
    got = read("think", f"Plan.{call}Yes. <think> is a marker.")
    assert got[1:] == ("Yes. <think> is a marker.", ["get_weather"], len("Plan."))


SPELLED = {
    "think": ("Plan.", "</think>", ["<think>", "</think>", "<tool_call>"]),
    "gemma": (
        "<|channel>thought\nPlan.",
        "<channel|>",
        ["<|channel>", "<channel|>", "<|tool_call>"],
    ),
    "gpt-oss": (
        "<|channel|>analysis<|message|>Plan.",
        ON + "<|channel|>final<|message|>",
        ["<|end|>", "<|start|>assistant", "<|channel|>", "<|message|>"],
    ),
    "muse": (
        " to=self<|message|>Plan.",
        "<|eom|><|start|>assistant to=user<|message|>",
        ["<|eom|>", "<|start|>assistant", "<|message|>"],
    ),
}


@pytest.mark.parametrize(
    "family, marker", [(f, m) for f, (*_, markers) in SPELLED.items() for m in markers]
)
def test_the_text_of_a_marker_from_ordinary_tokens_is_text(family, marker):
    """In the reasoning and in the answer."""
    tok = FAMILIES[family]
    opened, between, _ = SPELLED[family]
    quote = spelled(tok, f" A {marker} here.")
    ids = [*tok.encode(opened), *quote, *tok.encode(between), *tok.encode("Yes.")]
    reasoning, content, calls, _ = read(family, [*ids, *quote])
    assert reasoning == f"Plan. A {marker} here."
    assert content == f"Yes. A {marker} here." and not calls


@pytest.mark.parametrize("route", [True, False], ids=["routed", "inline"])
@pytest.mark.parametrize(
    "family, block, answer",
    [
        ("gpt-oss", WHY, "<|start|>assistant<|channel|>final<|message|>Yes."),
        ("gpt-oss", "<|channel|>analysis", "<|start|>assistant" + NOTE),
        (
            "muse",
            " to=self<|message|>Plan.",
            "<|start|>assistant to=user<|message|>Yes.",
        ),
    ],
    ids=["gpt-oss", "gpt-oss-in-the-head", "muse"],
)
def test_the_next_message_ends_one_without_an_end(family, block, answer, route):
    """Else the answer is reasoning and the client gets none."""
    text = answer.split("<|message|>")[1]
    reasoning, content, _, counted = read(family, block + answer, route=route)
    if route:
        assert reasoning == (block.partition("<|message|>")[2]) and content == text
    else:
        assert content.endswith(text) and "<|start|>" not in content
    # As with an end marker, the last token that leaves the block does not count;
    # neither does the stop token behind the block alone.
    frame = len(FAMILIES[family].encode("<|start|>assistant")) - 1
    alone = read(family, block)[3] - 1
    assert counted == (alone + frame if "<|message|>" in block else 0)


def test_the_next_message_ends_a_call_without_an_end():
    written = CALL.removesuffix("<|call|>") + "<|start|>assistant" + NOTE
    _, content, calls, _ = read("gpt-oss", written)
    assert (content, calls) == ("Let me look.", ["get_weather"])


@pytest.mark.parametrize(
    "head, target",
    [
        ("commentary<|channel|>analysis", "reasoning"),
        ("commentary <|channel|>analysis", "reasoning"),
        ("commentary to=assistant<|channel|>analysis", "reasoning"),
        ("commentary<|channel|>final", "normal"),
        ("commentary<|channel|>commentary", "normal"),
        ("commentary<|channel|>commentary to=functions.get_weather json", "tool"),
        ("analysis<|channel|>final", "reasoning"),
        ("final<|channel|>analysis", "normal"),
        ("commentary", "normal"),
    ],
)
def test_a_channel_ahead_of_another_does_not_name_the_text(head, target):
    """gpt-oss writes a stray `commentary` ahead of its reasoning at times."""
    assert route_label(FAMILIES["gpt-oss"], head) == target
    text = "<|channel|>" + head + "<|message|>Hm.<|end|>"
    reasoning, content, _, counted = read("gpt-oss", text, tools=None)
    if target != "tool":
        shown = (reasoning, content)
        assert shown == (("Hm.", "") if target == "reasoning" else ("", "Hm."))
        assert (counted > 0) == (target == "reasoning")


@pytest.mark.parametrize("channel", ["analysis", "commentary"])
def test_a_recipient_ahead_of_the_channel_is_no_reasoning_to_the_budget(channel):
    """Else a spent budget closes the call in its arguments."""
    call = CALL.replace("commentary", channel)
    reasoning, content, calls, counted = read("gpt-oss", WHY + ON + call, budget=99)
    assert (reasoning, content, calls) == ("I need the tool.", "", ["get_weather"])
    assert counted == read("gpt-oss", WHY + "<|end|>")[3]
    # A reader's name ahead of the channel leaves the channel to say it.
    note = f" to=user<|channel|>{channel}<|message|>Hm.<|end|>"
    assert (read("gpt-oss", note)[3] > 0) == (channel == "analysis")

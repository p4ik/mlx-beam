"""A client that takes one tool call a turn gets one: the answer ends behind it, and
the model stops. What the model writes is said by the test; all else is the server's."""

import json
import pkgutil
import queue
import random
import re
import threading
from concurrent.futures import ThreadPoolExecutor

import mlx.core as mx
import pytest

from mlx_beam._vendor.mlx_lm import tokenizer_utils, tool_parsers
from mlx_beam._vendor.mlx_lm.models import llama
from mlx_beam._vendor.mlx_lm.tool_parsers import (
    atem,
    function_gemma,
    gemma4,
    glm47,
    harmony,
    json_tools,
    kimi_k2,
    kimi_k3,
    laguna,
    longcat,
    minicpm5,
    minimax_m2,
    mistral,
    muse_spark,
    pythonic,
    qwen3_coder,
)
from mlx_beam.api import repair
from mlx_beam.api.text import TextAssembler, ToolCallParser
from mlx_beam.engine import Engine
from mlx_beam.engine.request import ResultStream, TokenEvent
from mlx_beam.server import BeamServer, Handler, Served
from mlx_beam.tool_parsers import qwen4
from tests.stub_tokenizer import EOS, TOOL_END, TOOL_START, StubTokenizer
from tests.test_answers_over_http import (  # noqa: F401 - fixtures among them
    CHAT,
    COMPLETIONS,
    MESSAGES,
    RESPONSES,
    body_with_tools,
    engine,
    model_writes,
    post,
    serve,
)
from tests.test_families import (
    HARMONY_SPECIALS,
    MUSE_SPECIALS,
    XTML_SPECIALS,
    _split_specials,
)
from tests.test_own_turns import CharHF
from tests.test_quantized_kv import TINY_LLAMA
from tests.test_speculative import OracleProposer, tiny_qwen35

ONE_CALL = {
    CHAT: {"parallel_tool_calls": False},
    MESSAGES: {"tool_choice": {"type": "auto", "disable_parallel_tool_use": True}},
    RESPONSES: {"parallel_tool_calls": False},
}
MORE_CALLS = {
    CHAT: {"parallel_tool_calls": True},
    MESSAGES: {"tool_choice": {"type": "auto", "disable_parallel_tool_use": False}},
    RESPONSES: {"parallel_tool_calls": True},
}
ENDS_WITH_A_CALL = {
    CHAT: "tool_calls",
    MESSAGES: "tool_use",
    RESPONSES: "completed",
}
ENDS_AT_THE_LIMIT = {
    CHAT: "length",
    MESSAGES: "max_tokens",
    RESPONSES: "incomplete",
}
ONE_TEXT = {
    "type": "object",
    "properties": {"x": {"type": "string"}},
    "required": ["x"],
    "additionalProperties": False,
}
every_url = pytest.mark.parametrize("url", ONE_CALL)
every_way = pytest.mark.parametrize("stream", [False, True])


def read(url, answer):
    """The text, the calls and the end of an answer as a client of the API reads them,
    and how many tokens it counts."""
    if url == CHAT:
        parts = answer if isinstance(answer, list) else [answer]
        choices = [part["choices"][0] for part in parts if part["choices"]]
        said = [c.get("delta") or c.get("message") or {} for c in choices]
        text = "".join(m.get("content") or "" for m in said)
        calls = [c["function"] for m in said for c in m.get("tool_calls") or []]
        calls = [(c["name"], json.loads(c["arguments"])) for c in calls]
        used = parts[-1]["usage"]["completion_tokens"]
        return text, calls, choices[-1]["finish_reason"], used
    if url == RESPONSES:
        if isinstance(answer, list):
            done = [e["item"] for e in answer if e["type"].endswith("output_item.done")]
            answer = answer[-1]["response"]
            assert done == answer["output"]
        items = answer["output"]
        texts = [i["content"][0]["text"] for i in items if i["type"] == "message"]
        calls = [i for i in items if i["type"] == "function_call"]
        calls = [(c["name"], json.loads(c["arguments"])) for c in calls]
        return "".join(texts), calls, answer["status"], answer["usage"]["output_tokens"]
    if isinstance(answer, list):
        return read_events(answer)
    blocks = answer["content"]
    text = "".join(b["text"] for b in blocks if b["type"] == "text")
    calls = [(b["name"], b["input"]) for b in blocks if b["type"] == "tool_use"]
    return text, calls, answer["stop_reason"], answer["usage"]["output_tokens"]


def read_events(events):
    """`read` for the events of Messages."""
    starts = [e["content_block"] for e in events if e["type"] == "content_block_start"]
    names = [b["name"] for b in starts if b["type"] == "tool_use"]
    deltas = [e["delta"] for e in events if e["type"] == "content_block_delta"]
    texts = [json.loads(d["partial_json"]) for d in deltas if "partial_json" in d]
    [end] = [e for e in events if e["type"] == "message_delta"]
    text = "".join(d.get("text", "") for d in deltas)
    calls = list(zip(names, texts, strict=True))
    return text, calls, end["delta"]["stop_reason"], end["usage"]["output_tokens"]


def ask(server, url, names, stream, is_strict=False, **fields):
    """`is_strict`: each tool has the text `x` and nothing else."""
    body = body_with_tools(url, names, stream=stream, **fields)
    if stream and url == CHAT:
        body["stream_options"] = {"include_usage": True}
    for tool in body["tools"] if is_strict else ():
        tool = tool.get("function", tool)
        tool["input_schema" if url == MESSAGES else "parameters"] = ONE_TEXT
        tool["strict"] = True
    return post(server, url, body)


# -- the formats ----------------------------------------------------------------


def qwen(name, x):
    parameter = f"<parameter=x>\n{x}\n</parameter>"
    return f"<tool_call>\n<function={name}>\n{parameter}\n</function>\n</tool_call>"


def glm(name, x):
    return f"{name}<arg_key>x</arg_key><arg_value>{x}</arg_value>"


def as_json(name, x):
    return json.dumps({"name": name, "arguments": {"x": x}})


def minimax(name, x):
    return f'<invoke name="{name}">\n<parameter name="x">{x}</parameter>\n</invoke>'


def muse(name, x):
    return (
        minimax(name, x).translate({ord("<"): "<atem:"}).replace("<atem:/", "</atem:")
    )


def k2(name, x, i=0):
    head = f"<|tool_call_begin|>functions.{name}:{i}<|tool_call_argument_begin|>"
    return f"{head}{json.dumps({'x': x})}<|tool_call_end|>"


def k3(name, x):
    argument = (
        f'<|open|>argument key="x" type="string"<|sep|>{x}<|close|>argument<|sep|>'
    )
    return f'<|open|>call tool="{name}"<|sep|>{argument}<|close|>call<|sep|>'


def gemma(name, x, quote='<|"|>'):
    return f"call:{name}{{x:{quote}{x}{quote}}}"


def small(name, x):
    return f'<function name="{name}"><param name="x">{x}</param></function>'


def gpt_oss(name, x, end):
    head = f" to=functions.{name}<|channel|>commentary json<|message|>"
    return head + json.dumps({"x": x}) + end


def of_mistral(name, x):
    return f"[TOOL_CALLS]{name}[ARGS]" + json.dumps({"x": x})


def block(module, *calls):
    return module.tool_call_start + "".join(calls) + module.tool_call_end


NOW, LATER = ("first", "now"), ("second", "later")
K2_SPECIALS = (
    *("<|tool_calls_section_begin|>", "<|tool_calls_section_end|>"),
    *("<|tool_call_begin|>", "<|tool_call_end|>", "<|tool_call_argument_begin|>"),
)
TO_MUSE = " to=first<|message|>"

# Of each format: its control tokens, what the model writes up to the end of the first
# call, and what it writes behind that.
FORMATS = {
    "json": (
        json_tools,
        (),
        block(json_tools, as_json(*NOW)),
        block(json_tools, as_json(*LATER)),
    ),
    "json, a list": (
        json_tools,
        (),
        f"<tool_call>[{as_json(*NOW)}, {as_json(*LATER)}]</tool_call>",
        "",
    ),
    "qwen3_coder": (qwen3_coder, (), qwen(*NOW), "\n" + qwen(*LATER)),
    "qwen4": (qwen4, (), qwen(*NOW), "\n" + qwen(*LATER)),
    "glm47": (glm47, (), block(glm47, glm(*NOW)), block(glm47, glm(*LATER))),
    "glm47, a list": (
        glm47,
        (),
        f"<tool_call>[{as_json(*NOW)}, {as_json(*LATER)}]</tool_call>",
        "",
    ),
    "laguna": (laguna, (), block(laguna, glm(*NOW)), block(laguna, glm(*LATER))),
    "longcat": (
        longcat,
        (),
        block(longcat, glm(*NOW).replace("arg_", "longcat_arg_")),
        block(longcat, glm(*LATER).replace("arg_", "longcat_arg_")),
    ),
    "minicpm5": (minicpm5, (), small(*NOW), small(*LATER)),
    "minimax_m2": (
        minimax_m2,
        ("<minimax:tool_call>", "</minimax:tool_call>"),
        "<minimax:tool_call>\n" + minimax(*NOW),
        "\n" + minimax(*LATER) + "\n</minimax:tool_call>",
    ),
    "muse_spark": (
        muse_spark,
        (),
        "<atem:function_calls>\n" + muse(*NOW),
        "\n" + muse(*LATER) + "\n</atem:function_calls>",
    ),
    "muse, one block": (
        atem,
        MUSE_SPECIALS,
        TO_MUSE + "<atem:function_calls>\n" + muse(*NOW),
        "\n" + muse(*LATER) + "\n</atem:function_calls>",
    ),
    "muse, a message each": (
        atem,
        MUSE_SPECIALS,
        TO_MUSE + "<atem:function_calls>\n" + muse(*NOW),
        "\n</atem:function_calls><|eom|><|start|>assistant to=second<|message|>"
        + block(muse_spark, muse(*LATER)),
    ),
    "kimi_k2": (
        kimi_k2,
        K2_SPECIALS,
        "<|tool_calls_section_begin|>" + k2(*NOW),
        k2(*LATER, 1) + "<|tool_calls_section_end|>",
    ),
    "kimi_k3": (
        kimi_k3,
        XTML_SPECIALS,
        "<|open|>tools<|sep|>" + k3(*NOW),
        k3(*LATER) + "<|close|>tools<|sep|>",
    ),
    "gemma4": (
        gemma4,
        ("<|tool_call>", "<tool_call|>", '<|"|>'),
        block(gemma4, gemma(*NOW)),
        block(gemma4, gemma(*LATER)),
    ),
    "gemma4, one block": (
        gemma4,
        ("<|tool_call>", "<tool_call|>", '<|"|>'),
        block(gemma4, gemma(*NOW), gemma(*LATER)),
        "",
    ),
    "function_gemma": (
        function_gemma,
        ("<escape>",),
        block(function_gemma, gemma(*NOW, "<escape>")),
        block(function_gemma, gemma(*LATER, "<escape>")),
    ),
    "pythonic": (
        pythonic,
        ("<|tool_call_start|>", "<|tool_call_end|>"),
        block(pythonic, '[first(x="now")]'),
        block(pythonic, '[second(x="later")]'),
    ),
    "pythonic, a list": (
        pythonic,
        ("<|tool_call_start|>", "<|tool_call_end|>"),
        block(pythonic, '[first(x="now"), second(x="later")]'),
        "",
    ),
    # Nothing but the next one ends a call.
    "mistral": (
        mistral,
        ("[TOOL_CALLS]", "[ARGS]"),
        of_mistral(*NOW) + "[TOOL_CALLS]",
        of_mistral(*LATER).removeprefix("[TOOL_CALLS]"),
    ),
    "mistral, a list": (
        mistral,
        ("[TOOL_CALLS]", "[ARGS]"),
        f"[TOOL_CALLS][{as_json(*NOW)}, {as_json(*LATER)}]<eos>",
        "",
    ),
    # Its own end marker ends the generation; a message can end without it.
    "gpt-oss": (
        harmony,
        HARMONY_SPECIALS,
        gpt_oss(*NOW, "<|end|>"),
        "<|start|>assistant" + gpt_oss(*LATER, "<|call|>"),
    ),
}


def tokenizer_of(module, specials):
    """One token for each control token and each other character."""
    template = (
        "{% if tools %}{{ tools | tojson }}{% endif %}"
        "{% for m in messages %}{{ m.role }}: {{ m.content }}\n{% endfor %}"
    )
    if "<think>" in specials:
        template += "{% if enable_thinking is false %}<think></think>{% endif %}"
    hf = CharHF((*specials, "<eos>"), template)
    name = module.__name__.rpartition(".")[2]
    markers = qwen3_coder if module is qwen4 else module
    tok = tokenizer_utils.TokenizerWrapper(
        hf,
        eos_token_ids=hf.encode("<eos>"),
        tool_parser=module.parse_tool_call,
        tool_call_start=markers.tool_call_start,
        tool_call_end=markers.tool_call_end,
    )
    tok._tool_parser_type = name
    return tok


@pytest.mark.parametrize("name", FORMATS)
@every_way
@every_url
def test_the_answer_ends_behind_the_first_call(
    serve, model_writes, url, stream, name  # noqa: F811
):
    module, specials, first, rest = FORMATS[name]
    tok = tokenizer_of(module, specials)
    # The opener of Harmony and Muse stands where the message begins.
    note = "" if first.startswith(" to=") else "Let me look. "
    upto = tok.encode(note + first)
    written = tok.encode((note + first + rest).removesuffix("<eos>") + "<eos>")
    server = serve(tok)
    names = [NOW[0], LATER[0]]
    both = [("first", {"x": "now"}), ("second", {"x": "later"})]

    model_writes(written)
    for fields in ({}, MORE_CALLS[url]):
        text, calls, end, _ = read(url, ask(server, url, names, stream, **fields))
        assert (text.strip(), calls) == (note.strip(), both)
        assert end == ENDS_WITH_A_CALL[url]

    answer = ask(server, url, names, stream, **ONE_CALL[url])
    text, calls, end, used = read(url, answer)
    assert (text, calls) == (note, both[:1])
    assert end == ENDS_WITH_A_CALL[url]
    assert "later" not in json.dumps(answer)
    assert used == len(upto)


def test_every_parser_has_a_format_here():
    modules = {name for _, name, _ in pkgutil.iter_modules(tool_parsers.__path__)}
    assert modules <= {FORMATS[f][0].__name__.rpartition(".")[2] for f in FORMATS}


# -- which call is the first ----------------------------------------------------


@every_way
@every_url
def test_a_call_that_comes_out_as_text_is_not_the_one(
    serve, model_writes, url, stream  # noqa: F811
):
    """Of a strict tool the first does not fit, the second cannot be read."""
    tok = tokenizer_of(json_tools, ())
    unfit = block(json_tools, json.dumps({"name": "first", "arguments": {"y": 1}}))
    unread = block(json_tools, "first now")
    wanted, unwanted = (block(json_tools, as_json(*c)) for c in (NOW, LATER))
    model_writes(tok.encode(unfit + unread + wanted + unwanted + "<eos>"))
    fields = {"is_strict": True, **ONE_CALL[url]}
    answer = ask(serve(tok), url, ["first", "second"], stream, **fields)
    text, calls, end, used = read(url, answer)
    assert (text, calls) == (unfit + unread, [("first", {"x": "now"})])
    assert end == ENDS_WITH_A_CALL[url]
    assert used == len(tok.encode(unfit + unread + wanted))


# The formats where the model stops inside of a block.
ENDS_IN_A_BLOCK = {
    *("minimax_m2", "muse_spark", "muse, one block", "muse, a message each"),
    *("kimi_k2", "kimi_k3", "mistral", "mistral, a list"),
}
LISTS = [name for name in FORMATS if name.endswith("a list")]


@pytest.mark.parametrize("what", ["the first", "the second", "the end"])
@pytest.mark.parametrize("name", LISTS)
@every_way
@every_url
def test_a_list_that_comes_out_as_text_gives_no_call(
    serve, model_writes, url, stream, name, what  # noqa: F811
):
    """One call in it does not fit its strict tool, or the list has no end: all of it
    is read, or nothing."""
    module, specials, written, _ = FORMATS[name]
    tok, names = tokenizer_of(module, specials), ["first", "second"]
    written = written.removesuffix("<eos>")
    first, second = (found.start() for found in re.finditer(r"\bx\b", written))
    if what == "the end":
        written = written[: second + 4]
    else:
        at = first if what == "the first" else second
        written = f"{written[:at]}y{written[at + 1:]}"
    model_writes(tok.encode(written + "<eos>"))
    server = serve(tok)
    for fields in ({}, ONE_CALL[url]):
        answer = ask(server, url, names, stream, is_strict=True, **fields)
        text, calls, _, used = read(url, answer)
        assert (text, calls) == (written, [])
        assert used == len(tok.encode(written + "<eos>"))


QUOTED = {
    "minimax_m2": "</invoke>",
    "muse_spark": "</atem:invoke>",
    "kimi_k2": "<|tool_call_end|>",
    "kimi_k3": "<|close|>call<|sep|>",
    "mistral": "[TOOL_CALLS]second[ARGS]{}",
}


@pytest.mark.parametrize("name", QUOTED)
@every_url
def test_the_end_of_a_call_that_stands_in_its_text_ends_nothing(
    serve, model_writes, url, name  # noqa: F811
):
    """As an agent writes that works on a parser of calls."""
    module, specials, first, rest = FORMATS[name]
    tok = tokenizer_of(module, specials)
    value = f"now {QUOTED[name]} now"
    first = first.replace("now", value)
    model_writes(tok.encode(first + rest + "<eos>"))
    fields = ONE_CALL[url]
    answer = ask(serve(tok), url, ["first", "second"], False, **fields)
    text, calls, _, _ = read(url, answer)
    later = ("second", {"x": "later"})
    assert (text, calls) == {
        "mistral": ("", [("first", {"x": value})]),
        # The parsers that cannot read the call: this one passes over it, and the
        # others over the block.
        "kimi_k3": ("", [later]),
    }.get(name, (first + rest, []))


@pytest.mark.parametrize("name", ["minimax_m2", "kimi_k2"])
@every_url
def test_a_call_that_the_reasoning_makes_up_is_not_the_one(
    serve, model_writes, url, name  # noqa: F811
):
    """In the reasoning only a tool of the request is called."""
    module, specials, first, rest = FORMATS[name]
    tok = tokenizer_of(module, ("<think>", "</think>", *specials))
    made_up = (first + rest).replace("first", "zzz").replace("later", "thought")
    model_writes(tok.encode(f"<think>Hm {made_up}</think>{first}{rest}<eos>"))
    answer = ask(serve(tok), url, ["first", "second"], False, **ONE_CALL[url])
    _, calls, end, _ = read(url, answer)
    assert calls == [("first", {"x": "now"})]
    assert end == ENDS_WITH_A_CALL[url]


def truncated(answer):
    """What the answer says of a cut by the limit; Messages does not."""
    if isinstance(answer, list):
        return truncated(answer[-1].get("response", answer[-1]))
    usage = answer.get("usage", {})
    names = ("completion_tokens_details", "output_tokens_details")
    return [usage[name]["response_truncated"] for name in names if name in usage]


@every_way
@every_url
def test_a_call_the_limit_cuts_keeps_that_reason(
    serve, model_writes, url, stream  # noqa: F811
):
    """Whether an argument was still to come, nobody knows. A call that is whole has
    nothing behind it that the limit could cut."""
    for module, specials, written, is_whole in (
        (glm47, (), "<tool_call>" + glm(*NOW), False),
        (glm47, (), block(glm47, glm(*NOW)), True),
        (mistral, ("[TOOL_CALLS]",), of_mistral(*NOW), False),
        (mistral, ("[TOOL_CALLS]",), of_mistral(*NOW) + "[TOOL_CALLS]", True),
    ):
        tok = tokenizer_of(module, specials)
        ids = tok.encode(written)
        model_writes(ids, finish="length")
        answer = ask(serve(tok), url, ["first", "second"], stream, **ONE_CALL[url])
        _, calls, end, used = read(url, answer)
        assert (calls, used) == ([("first", {"x": "now"})], len(ids))
        assert end == (ENDS_WITH_A_CALL if is_whole else ENDS_AT_THE_LIMIT)[url]
        assert truncated(answer) == ([] if url == MESSAGES else [not is_whole])


@every_way
@pytest.mark.parametrize("url, stop", [(CHAT, "stop"), (MESSAGES, "stop_sequences")])
def test_a_stop_string_ends_the_text_in_front_of_the_call(
    serve, model_writes, url, stop, stream  # noqa: F811
):
    tok = tokenizer_of(json_tools, ())
    first, second = (block(json_tools, as_json(*c)) for c in (NOW, LATER))
    server, by_word = serve(tok), {CHAT: "stop", MESSAGES: "stop_sequence"}[url]
    for written, word, text, upto in (
        ("Let me look. " + first, "look", "Let me ", "Let me look"),
        ("Hm. " + first + "Then" + second, "Then", "Hm. ", "Hm. " + first),
    ):
        model_writes(tok.encode(written + "<eos>"))
        fields = {stop: [word], **ONE_CALL[url]}
        answer = ask(server, url, ["first", "second"], stream, **fields)
        got, calls, end, used = read(url, answer)
        is_call = word == "Then"
        assert (got, calls) == (text, [("first", {"x": "now"})] if is_call else [])
        assert end == (ENDS_WITH_A_CALL[url] if is_call else by_word)
        assert used == len(tok.encode(upto))


@pytest.mark.parametrize("name", ["json", "minimax_m2", "mistral"])
@every_way
def test_the_log_probabilities_are_those_of_the_text(
    serve, model_writes, stream, name  # noqa: F811
):
    module, specials, first, rest = FORMATS[name]
    tok, note = tokenizer_of(module, specials), "Let me look. "
    model_writes(tok.encode(note + first + rest + "<eos>"))
    fields = {"logprobs": True, **ONE_CALL[CHAT]}
    answer = ask(serve(tok), CHAT, ["first", "second"], stream, **fields)
    assert read(CHAT, answer)[:2] == (note, [("first", {"x": "now"})])
    choices = [c for part in (answer if stream else [answer]) for c in part["choices"]]
    found = [item for c in choices for item in c["logprobs"]["content"]]
    assert "".join(item["token"] for item in found) == note


# -- with and without the field -------------------------------------------------


def outcome(tok, pieces, is_strict, *, finish="stop", one_call=True):
    """What comes out of an answer in these tokens: texts and calls in their order, the
    reason for the end, and how many tokens it took."""
    vocabulary = tok._tokenizer._vocab
    ids = [vocabulary.setdefault(piece, len(vocabulary) + 1) for piece in pieces]
    function = {"parameters": ONE_TEXT, "strict": is_strict}
    tools = [
        {"type": "function", "function": {"name": name, **function}}
        for name in ("first", "second")
    ]
    asm = TextAssembler(tok, prompt_tokens=[], tools=tools, one_call=one_call)
    said = []
    for i, token in enumerate(ids):
        end = finish if i == len(ids) - 1 else None
        delta = asm.feed(TokenEvent(token, -0.1, end))
        for step in delta.steps or [delta]:
            if step.content and said and isinstance(said[-1], str):
                said[-1] += step.content
            elif step.content:
                said.append(step.content)
            said += [call["function"] for call in step.tool_calls]
        if delta.finish_reason:
            break
    return said, delta.finish_reason, asm.tokens


def in_tokens(text, specials, draw):
    """The text cut anywhere, but each control token whole."""
    pieces = []
    for part in _split_specials(text, (*specials, "<eos>")):
        while part:
            size = len(part) if part in (*specials, "<eos>") else draw.choice((1, 3, 9))
            pieces.append(part[:size])
            part = part[size:]
    return pieces


def broken(text, draw):
    """The text as a model can spoil it: another parameter, or some of it missing."""
    places = [found.start() for found in re.finditer(r"\bx\b", text)]
    for at in draw.sample(places, draw.choice((0, 0, 1))):
        text = f"{text[:at]}y{text[at + 1:]}"
    if draw.random() < 0.3:
        at = draw.randrange(len(text))
        text = text[:at] + text[at + draw.choice((1, 5)) :]
    return text


@pytest.mark.parametrize("name", FORMATS)
def test_the_client_gets_the_beginning_of_what_it_gets_without_the_field(name):
    """Up to the first call, and no call where none comes out. Where calls have an end
    of their own in a block, the model stops there: then it is the answer of a model
    that ends the block behind this call."""
    draw = random.Random(name)
    module, specials, first, rest = FORMATS[name]
    tok = tokenizer_of(module, specials)
    both, seen = (first + rest).removesuffix("<eos>"), set()
    for _ in range(200):
        parts = [broken(both, draw)]
        if not first.startswith(" to="):  # A message begins there.
            parts.insert(0, draw.choice(("", "Hm. ", "a < b [x] ")))
            parts += draw.choice(([], ["\n", both], [" Then ", both]))
        text, finish = "".join(parts), "stop"
        if draw.random() < 0.3:
            text, finish = text[: draw.randrange(1, len(text))], "length"
        pieces = in_tokens(text + "<eos>" * (finish == "stop"), specials, draw)
        is_strict = draw.random() < 0.5
        one, end, used = outcome(tok, pieces, is_strict, finish=finish)
        if end == "tool_calls" and name in ENDS_IN_A_BLOCK:
            # Of Mistral's the last token is the start of the next call, or the end.
            there = "".join(pieces[: used - (module is mistral)])
            there += (tok.tool_call_end or "") + "<eos>"
            pieces, finish = in_tokens(there, specials, draw), "stop"
        want, _, _ = outcome(tok, pieces, is_strict, finish=finish, one_call=False)
        at = next((i for i, part in enumerate(want) if not isinstance(part, str)), None)
        assert one == (want if at is None else want[: at + 1]), text
        assert at is not None or end != "tool_calls"
        seen.add(at is not None)
    assert seen == {True, False}


def test_a_call_that_could_be_mended_is_not_ahead_of_its_block():
    """A block that can be read is not mended: its parser passes over this call."""
    _, specials, _, rest = FORMATS["kimi_k3"]
    tok = tokenizer_of(kimi_k3, specials)
    body = '<|open|>json type="object"<|sep|>{"x": "now",}<|close|>json<|sep|>'
    first = f'<|open|>call tool="first"<|sep|>{body}<|close|>call<|sep|>'
    text = kimi_k3.tool_call_start + first + rest + "<eos>"
    pieces = in_tokens(text, specials, random.Random(1))
    [without], _, _ = outcome(tok, pieces, True, one_call=False)
    assert outcome(tok, pieces, True)[0] == [without] and without["name"] == "second"


@pytest.mark.parametrize("name", FORMATS)
def test_the_tokens_may_end_anywhere(name):
    """The same answer, from the token on that holds the end of the call."""
    draw = random.Random(name)
    module, specials, first, rest = FORMATS[name]
    tok, text = tokenizer_of(module, specials), (first + rest).removesuffix("<eos>")
    for _ in range(20):
        pieces = in_tokens(text + "<eos>", specials, draw)
        said, end, used = outcome(tok, pieces, True)
        assert [call["name"] for call in said] == ["first"] and end == "tool_calls"
        upto = len("".join(pieces[:used]))
        assert upto - len(pieces[used - 1]) < len(first) <= upto, pieces


# -- the log --------------------------------------------------------------------


def parser_of(module, schema, is_strict=True):
    """The parser as a request has it that offers the tool `first`."""
    function = {"name": "first", "strict": is_strict, "parameters": schema}
    markers = qwen3_coder if module is qwen4 else module
    return ToolCallParser(
        module.parse_tool_call,
        [{"type": "function", "function": function}],
        False,
        start=markers.tool_call_start,
        end=markers.tool_call_end,
        dialect=module.__name__.rpartition(".")[2],
        label_end="<|message|>" if module is harmony else None,
    )


def test_a_look_ahead_leaves_no_trace(caplog):
    """The marker in an argument ends no call, also where two come at once."""
    parser = parser_of(mistral, ONE_TEXT)
    value = "secret [TOOL_CALLS] " * 3
    call = of_mistral("first", value).removeprefix("[TOOL_CALLS]")
    before = dict(repair.STATS)
    with caplog.at_level("DEBUG"):
        assert parser.first_of(call, 0) == []
        [found] = parser.first_of(call + "[TOOL_CALLS]second[TOOL_CALLS]", 0)
    assert json.loads(found["function"]["arguments"]) == {"x": value}
    assert not caplog.records
    assert repair.STATS == {**before, "strict": before["strict"] + 1}


@pytest.mark.parametrize("name", FORMATS)
def test_no_value_of_an_argument_is_in_the_log(name, caplog):
    """Of a call that cannot be read, and of one that does not fit."""
    module, _, first, _ = FORMATS[name]
    parser = parser_of(module, {**ONE_TEXT, "required": ["z"]})
    text = first.replace("now", "secret").removeprefix(parser._start)
    before = repair.STATS["failed"]
    for written in (text.removesuffix(parser._end), text[: text.index("secret") + 6]):
        with caplog.at_level("DEBUG"):
            calls, unparsed = parser([(written, True)])
        assert calls == [] and written in unparsed[0]
    assert repair.STATS["failed"] == before + 2 and len(caplog.records) == 2
    assert "secret" not in caplog.text


def test_the_log_says_where_a_call_cannot_be_read(caplog):
    parser_of(json_tools, ONE_TEXT)([('{"name": "secret" "x"}', True)])
    parser_of(harmony, ONE_TEXT)([("commentary to=functions.secret", False)])
    said = [record.getMessage() for record in caplog.records]
    assert "22 characters" in said[0] and "delimiter at character 18" in said[0]
    assert "before its arguments, after 30 characters" in said[1]
    assert "secret" not in caplog.text


# -- with a model ---------------------------------------------------------------

# What the model writes behind each token: calls without an end, or a single one.
ENDLESS = {7: TOOL_START, TOOL_START: 20, 20: TOOL_END, TOOL_END: TOOL_START}
ONCE = {**ENDLESS, TOOL_END: EOS}
CALL = [TOOL_START, 20, TOOL_END]
RESULT = 8
DEPTH = 3


def tiny_llama():
    args = llama.ModelArgs(**TINY_LLAMA, tie_word_embeddings=False)
    return llama.Model(args)


def writing(build, follows):
    """A model of random weights that writes by `follows`: of what it reads, the last
    token says the next one, and all the others how likely that is."""
    mx.random.seed(3)
    model = build()
    parts = {name.rpartition(".")[2]: part for name, part in model.named_modules()}
    size = parts["embed_tokens"].weight.shape[1]
    # A place for each token that the model goes on from; all others share one.
    place = {token: i for i, token in enumerate(follows)}
    rows = [place.get(token, size - 1) for token in range(64)]
    embedding = mx.random.normal((64, size)) * 0.2
    # Four times what the layers add decides the token (CPU, 2027-01-01).
    embedding[mx.arange(64), mx.array(rows)] = 4.0
    head = mx.zeros((64, size))
    for token, after in follows.items():
        head[after, place[token]] = 1.0
    parts["embed_tokens"].weight, parts["lm_head"].weight = embedding, head
    mx.eval(model.parameters())
    return model


class Writes(StubTokenizer):
    """Its template writes the calls of a turn as the model does."""

    def apply_chat_template(
        self, messages, add_generation_prompt=True, tokenize=True, tools=None, **kw
    ):
        ids = [2, 4] if tools else [2]
        for m in messages:
            ids += [{"user": 6, "assistant": 7, "tool": RESULT}[m["role"]]]
            ids += self.encode(m.get("content") or "")
            for call in m.get("tool_calls") or ():
                name = self.encode(call["function"]["name"])
                ids += [TOOL_START, *name, TOOL_END]
            ids += [EOS] if m["role"] == "assistant" else []
        ids += [7] if add_generation_prompt else []
        return ids if tokenize else self.as_text(tools, ids)


class Follows(OracleProposer):
    """Drafts what the model writes."""

    def __init__(self, follows):
        super().__init__(lambda call: self.depth)
        self._follows = follows

    def propose(self, uid, hidden, token, choose=None, depth=None):
        drafts, last = [], int(token.item())
        for _ in range(self.depth if depth is None else depth):
            last = self._follows.get(last, 0)
            drafts.append(last)
        return mx.array(drafts, dtype=mx.uint32)


class Running:
    """A server with a model of its own. `taken` has how many tokens the engine kept of
    each answer, `answers` the tokens of each and how likely they were. Where it
    `waits_for_the_server`, the model does not go on behind a whole call before the
    server has given the answer up."""

    def __init__(self, model, proposer):
        kw = {"proposer": proposer, "max_draft_tokens": DEPTH} if proposer else {}
        self.engine = running = Engine(model, **kw).start()
        if proposer:
            running.speculator.regulator.fixed = DEPTH
        self.taken, self.answers = queue.Queue(), {}
        self.waits_for_the_server = False
        self._given_up: dict[str, threading.Event] = {}
        self._key, self._step = running._store_key, running._gen.next
        self._give_up = running._request_cancel
        running._store_key, running._gen.next = self.key, self.step
        running._request_cancel = self.give_up
        self.http = BeamServer(Served(running, Writes(), "tiny"), "127.0.0.1", 0)
        listen = self.http.serve_forever
        threading.Thread(target=listen, args=(0.01,), daemon=True).start()

    def key(self, request, tokens):
        self.taken.put(len(tokens) - len(request.tokens))
        return self._key(request, tokens)

    def step(self, *args, **kw):
        for uid, answer in list(self.engine._live.items()):
            has_call = len(self.answers.get(uid, ())) >= len(CALL)
            if self.waits_for_the_server and has_call:
                assert self.given_up(answer.request.request_id).wait(10)
        prompts, written = self._step(*args, **kw)
        for r in written:
            token = (r.token, r.logprobs[r.token].item())
            self.answers.setdefault(r.uid, []).append(token)
        return prompts, written

    def given_up(self, request_id) -> threading.Event:
        return self._given_up.setdefault(request_id, threading.Event())

    def give_up(self, request_id):
        self._give_up(request_id)
        self.given_up(request_id).set()

    def stop(self):
        self.http.shutdown()
        self.http.server_close()
        self.engine.stop()


@pytest.fixture
def serve_model():
    started = []

    def start(build, follows, drafts=False) -> Running:
        proposer = Follows(follows) if drafts else None
        started.append(Running(writing(build, follows), proposer))
        return started[-1]

    yield start
    for running in started:
        running.stop()


def went_on(url, answer):
    """The client's next turn: the answer as it came, and the result of each call."""
    if url == RESPONSES:
        ids = [i["call_id"] for i in answer["output"] if i["type"] == "function_call"]
        kind = "function_call_output"
        results = [{"type": kind, "call_id": i, "output": "w3"} for i in ids]
        return {
            "input": [{"role": "user", "content": "w1"}, *answer["output"], *results]
        }
    first = {"role": "user", "content": "w1"}
    if url == CHAT:
        turn = answer["choices"][0]["message"]
        ids = [c["id"] for c in turn["tool_calls"]]
        results = [{"role": "tool", "tool_call_id": i, "content": "w3"} for i in ids]
        return {"messages": [first, turn, *results]}
    ids = [b["id"] for b in answer["content"] if b["type"] == "tool_use"]
    results = [{"type": "tool_result", "tool_use_id": i, "content": "w3"} for i in ids]
    turn = {"role": "assistant", "content": answer["content"]}
    return {"messages": [first, turn, {"role": "user", "content": results}]}


def prompt_and_cached(url, answer):
    usage = answer["usage"]
    if url == CHAT:
        return usage["prompt_tokens"], usage["prompt_tokens_details"]["cached_tokens"]
    if url == RESPONSES:
        return usage["input_tokens"], usage["input_tokens_details"]["cached_tokens"]
    cached = usage["cache_read_input_tokens"]
    return usage["input_tokens"] + cached, cached


LIMIT = {CHAT: "max_tokens", MESSAGES: "max_tokens", RESPONSES: "max_output_tokens"}
with_and_without_drafts = pytest.mark.parametrize("drafts", [False, True])


@with_and_without_drafts
@pytest.mark.parametrize("build", [tiny_llama, tiny_qwen35])
@every_url
def test_the_model_stops_behind_the_call(serve_model, url, build, drafts):
    running = serve_model(build, ENDLESS, drafts)
    fields = {LIMIT[url]: 24, "temperature": 0}
    _, calls, end, used = read(url, ask(running.http, url, ["w20"], False, **fields))
    assert (len(calls), end, used) == (8, ENDS_AT_THE_LIMIT[url], 24)
    assert running.taken.get(timeout=30) == 24

    running.waits_for_the_server = True
    fields |= ONE_CALL[url]
    _, calls, end, used = read(url, ask(running.http, url, ["w20"], False, **fields))
    assert (len(calls), end, used) == (1, ENDS_WITH_A_CALL[url], len(CALL))
    # Beside the call: the rest of its step, and the one step on its way.
    step = 1 + DEPTH if drafts else 1
    assert used <= running.taken.get(timeout=30) < used + 2 * step


@with_and_without_drafts
@pytest.mark.parametrize(
    "build, follows",
    [(tiny_llama, ENDLESS), (tiny_llama, ONCE), (tiny_qwen35, ONCE)],
    ids=["more calls", "one call", "one call, recurrent"],
)
@every_url
def test_the_next_turn_goes_on_from_the_call_in_the_cache(
    serve_model, url, build, follows, drafts
):
    """As an engine that reads all of the conversation: the same tokens, as likely."""
    running = serve_model(build, follows, drafts)
    running.waits_for_the_server = True
    fields = {LIMIT[url]: 12, "temperature": 0, **ONE_CALL[url]}
    answer = ask(running.http, url, ["w20"], False, **fields)
    _, calls, _, used = read(url, answer)
    assert (len(calls), used) == (1, len(CALL))
    prompt, _ = prompt_and_cached(url, answer)
    fields |= went_on(url, answer)
    answer = ask(running.http, url, ["w20"], False, **fields)
    assert prompt_and_cached(url, answer)[1] >= prompt + used

    cold = serve_model(build, follows, drafts)
    first = ask(cold.http, url, ["w20"], False, **fields)
    assert prompt_and_cached(url, first)[1] == 0
    warm, fresh = (list(r.answers.values())[-1][:3] for r in (running, cold))
    assert [token for token, _ in warm] == [token for token, _ in fresh] == CALL
    for (_, got), (_, want) in zip(warm, fresh, strict=True):
        # Another conversation is 1e-3 and more away (CPU, 2027-01-01).
        assert got == pytest.approx(want, abs=1e-5)


@with_and_without_drafts
def test_each_of_several_answers_gets_what_its_client_takes(serve_model, drafts):
    running = serve_model(tiny_llama, ENDLESS, drafts)
    asked = [(url, one) for url in ONE_CALL for one in (True, False)]

    def calls_of(url, one):
        fields = ONE_CALL[url] if one else {}
        limit = {LIMIT[url]: 12, "temperature": 0}
        answer = ask(running.http, url, ["w20"], True, **limit, **fields)
        return len(read(url, answer)[1])

    with ThreadPoolExecutor(len(asked)) as clients:
        counted = list(clients.map(lambda way: calls_of(*way), asked))
    assert counted == [1, 4] * len(ONE_CALL)


@every_way
@pytest.mark.parametrize(
    "url, fields, last",
    [
        *((url, fields, '"w20"') for url, fields in ONE_CALL.items()),
        (CHAT, {"stop": "w12"}, '"finish_reason": "stop"'),
        (COMPLETIONS, {"stop": "w12"}, '"finish_reason": "stop"'),
        (MESSAGES, {"stop_sequences": ["w12"]}, '"stop_sequence": "w12"'),
    ],
)
def test_the_model_is_stopped_before_the_client_reads_the_end(
    serve, engine, monkeypatch, url, fields, last, stream  # noqa: F811
):
    """One that reads slowly would hold the place of the answer, and one that sends its
    next turn at once would miss the prompt cache."""
    happened = []

    def submit(request):
        answer = ResultStream(request, lambda _: happened.append("stopped"))
        for token in (10, 12, TOOL_START, 20, TOOL_END, 11):
            if "w12" in str(fields) or token != 12:
                answer.put(TokenEvent(token, -0.1))
        return answer  # It has no end: the model goes on.

    flush, send_json = Handler._flush_pending, Handler._send_json

    def note_and_flush(handler):
        happened.append(handler._pending.decode())
        flush(handler)

    def note_and_send(handler, status, answer, headers=None):
        happened.append(json.dumps(answer))
        send_json(handler, status, answer, headers)

    monkeypatch.setattr(engine, "submit", submit)
    monkeypatch.setattr(Handler, "_flush_pending", note_and_flush)
    monkeypatch.setattr(Handler, "_send_json", note_and_send)
    body = body_with_tools(url, ["w20"], stream=stream, **fields)
    if url == COMPLETIONS:
        body = {"prompt": [1], "stream": stream, **fields}
    post(serve(), url, body)
    spaced = [text.replace('":"', '": "') for text in happened]
    at = next(i for i, text in enumerate(spaced) if last in text)
    assert "stopped" in happened[:at]

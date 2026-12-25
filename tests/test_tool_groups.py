"""Tools in groups (`namespace` on /v1/responses): the model reads one flat list
of unique names, and the client gets back the group and the name it sent."""

import pytest

from mlx_beam.api import responses, tool_names
from mlx_beam.api.errors import ApiError
from mlx_beam.api.fields import RESPONSES, ignored_fields
from mlx_beam.api.tool_names import ToolNames
from tests.stub_tokenizer import TOOL_END, TOOL_START, StubTokenizer
from tests.test_api import events
from tests.test_server import _through_the_sdk_stream_helper

CITY = {"type": "object", "properties": {"words": {"type": "string"}}}


def tool(name, **fields):
    return {"type": "function", "name": name, "parameters": CITY, **fields}


def group(name, *members, **fields):
    return {"type": "namespace", "name": name, "tools": list(members), **fields}


def parsed(tools, items="w1", **fields):
    body = {"input": items, "tools": tools, **fields}
    try:
        return responses.parse_responses_request(body, "m")
    except ApiError as e:
        pytest.fail(f"refused: {e.message}")


def offered(tools, **fields) -> list[dict]:
    """The functions as the chat template gets them."""
    return [t["function"] for t in parsed(tools, **fields).chat.tools or []]


def names(tools) -> list[str]:
    return [function["name"] for function in offered(tools)]


def test_the_model_reads_each_tool_of_a_group_under_a_name_of_its_own():
    tools = [
        tool("run"),
        group("demo", tool("run"), tool("weather")),
        group("other", tool("run")),
    ]
    assert names(tools) == ["run", "demo__run", "demo__weather", "other__run"]
    # As Codex joins them: one pair of underscores, whatever the parts have.
    assert names([group("mcp__demo__", tool("_run"))]) == ["mcp__demo__run"]


def test_no_two_tools_get_one_name():
    # The lone tool keeps its name, also when it stands behind the group.
    tools = [
        group("a", tool("b")),
        group("a_", tool("b")),
        tool("a__b"),
        tool("a__b_2"),
    ]
    assert names(tools) == ["a__b_3", "a__b_4", "a__b", "a__b_2"]
    # Also a lone one in the shape of Chat.
    lone = {"type": "function", "function": {"name": "a__b"}}
    assert names([lone, group("a", tool("b"))]) == ["a__b", "a__b_2"]


def test_a_tool_keeps_its_schema_and_the_group_s_words_stand_once():
    about = {"description": "One city at a time."}
    first, second = offered(
        [group("demo", tool("weather", description="Of a city."), tool("now"), **about)]
    )
    assert first["parameters"] == second["parameters"] == CITY
    assert first["description"] == "All demo__ tools: One city at a time.\n\nOf a city."
    assert "description" not in second
    [bare] = offered([group("demo", tool("now"), **about)])
    assert bare["description"] == "All demo__ tools: One city at a time."


@pytest.mark.parametrize("about", [None, "", "One city at a time."])
def test_the_tools_that_an_answer_repeats_give_the_same_prompt(about):
    nested = {"type": "function", "function": {"name": "now", "description": "Hi."}}
    members = [tool("weather"), nested, tool("run", strict=True)]
    fields = {} if about is None else {"description": about}
    first = parsed([tool("run"), group("demo", *members, **fields)])
    again = parsed(first.tools)
    # Also in the order of the fields: a template may write a tool as JSON.
    assert str(again.chat.tools) == str(first.chat.tools)
    assert again.tools == first.tools
    # A tool of a group is repeated as one outside: whole, and in one shape.
    [_, demo] = first.tools
    assert [t["name"] for t in demo["tools"]] == ["weather", "now", "run"]
    for repeated in demo["tools"]:
        assert {"type", "parameters", "strict"} <= repeated.keys()
        assert "function" not in repeated


class Named(StubTokenizer):
    """The stub parser names a call after its first word: here a word is a name."""

    def __init__(self):
        super().__init__()
        self._words[30], self._words[31] = "demo__weather ", "weather "
        self._ids |= {"demo__weather": 30, "weather": 31}


WEATHER = [tool("weather"), group("demo", tool("weather"))]


NESTED = {"type": "function", "function": {"name": "weather", "parameters": CITY}}


def answered(called: int, tools=WEATHER):
    """The events of an answer that calls the tool the model knows as `called`."""
    tok = Named()
    req = parsed(tools)
    gen = responses.to_generation_request(tok, req)
    responder = responses.ResponsesResponder(tok, req, gen.tokens)
    ids = [TOOL_START, called, 10, TOOL_END]
    return list(responder.stream(events(ids, "stop"), cached=0))


@pytest.mark.parametrize(
    "called, tools, sent",
    [
        (30, WEATHER, {"namespace": "demo", "name": "weather"}),
        (31, WEATHER, {"name": "weather"}),
        (30, [NESTED, group("demo", NESTED)], {"namespace": "demo", "name": "weather"}),
    ],
    ids=["in a group", "alone", "in the shape of Chat"],
)
def test_the_client_gets_the_names_it_sent(called, tools, sent):
    evs = answered(called, tools)
    [final] = evs[-1]["response"]["output"]
    items = [e["item"] for e in evs if e["type"].startswith("response.output_item")]
    assert len(items) == 2
    for item in (*items, final):
        assert item["type"] == "function_call"
        assert {k: item[k] for k in ("namespace", "name") if k in item} == sent
    [delta, done] = [e for e in evs if "function_call_arguments" in e["type"]]
    assert delta["delta"] == done["arguments"] == final["arguments"]
    assert done["name"] == "weather"
    assert {e["item_id"] for e in (delta, done)} == {i["id"] for i in (*items, final)}
    assert evs[-1]["response"]["tools"][1]["type"] == "namespace"
    _through_the_sdk_stream_helper(evs)


def test_the_call_comes_back_to_the_prompt_as_the_model_wrote_it():
    [item] = answered(30)[-1]["response"]["output"]
    result = {"type": "function_call_output", "call_id": item["call_id"]}
    items = [{"role": "user", "content": "w1"}, item, {**result, "output": "w3"}]

    def called(tools, **fields):
        [_, turn, _] = parsed(tools, items, **fields).chat.messages
        return turn["tool_calls"][0]["function"]["name"]

    assert called(WEATHER) == "demo__weather"
    # The same name while the model may not call, and once the group is gone.
    assert called(WEATHER, tool_choice="none") == "demo__weather"
    assert called([]) == "demo__weather"
    # The name of this request, where another tool has the joined one.
    assert called([*WEATHER, tool("demo__weather")]) == "demo__weather_2"
    # The request of the client stays as it is.
    assert item["name"] == "weather"


def called(tools, *calls, **fields) -> list[str]:
    """The names in the prompt for old calls, each a pair of a group and a name."""
    items = [{"role": "user", "content": "w1"}]
    for i, (of, name) in enumerate(calls):
        call = {"type": "function_call", "call_id": f"c{i}", "name": name}
        items.append({**call, "arguments": "{}"} | ({"namespace": of} if of else {}))
        items.append({"type": "function_call_output", "call_id": f"c{i}", "output": ""})
    req = parsed(tools, items, **fields)
    turns = [m for m in req.chat.messages if m.get("tool_calls")]
    return [turn["tool_calls"][0]["function"]["name"] for turn in turns]


def test_an_old_call_does_not_read_as_a_call_of_another_tool():
    old = ("a", "b__c")
    # A tool of another group, or one outside the groups, has the joined name.
    assert called([group("a__b", tool("c"))], old) == ["a__b__c_2"]
    # The same while the model may not call.
    quiet = {"tool_choice": "none"}
    assert called([group("a__b", tool("c"))], old, **quiet) == ["a__b__c_2"]
    assert called([tool("a__b__c")], old, (None, "a__b__c")) == ["a__b__c_2", "a__b__c"]
    # None of them is declared: the first call keeps the name, each time.
    calls = [old, ("a__b", "c"), old, ("a__b", "c")]
    assert called([], *calls) == ["a__b__c", "a__b__c_2"] * 2
    # A call outside the groups has no other name, wherever it stands.
    assert called([], old, (None, "a__b__c")) == ["a__b__c_2", "a__b__c"]


def test_old_calls_do_not_rename_a_declared_tool():
    tools = [group("a__b", tool("c"))]
    calls = [(None, "a__b__c"), ("a", "b__c"), ("a__b", "c")]
    assert called(tools, *calls) == ["a__b__c", "a__b__c_2", "a__b__c"]
    items = [{"type": "function_call", "name": "a__b__c", "arguments": "{}"}]
    [offered_tool] = parsed(tools, items).chat.tools
    assert offered_tool["function"]["name"] == "a__b__c"


@pytest.mark.parametrize("choice", ["auto", "none"])
def test_a_long_name_of_a_group_is_refused_before_it_is_joined(choice, monkeypatch):
    """It would stand in front of each tool of the group."""
    longest = "g" * 128
    [name] = names([group(longest, tool("b"))])
    assert name == f"{longest}__b"
    monkeypatch.setattr(tool_names, "joined", lambda *_: pytest.fail("joined"))
    tools = [group(longest + "g", tool("b"), tool("c"))]
    body = {"input": "w1", "tools": tools, "tool_choice": choice}
    with pytest.raises(ApiError, match=r"^tools\[0\]\.name is longer than 128") as exc:
        responses.parse_responses_request(body, "m")
    assert exc.value.param == "tools"


def test_the_next_number_follows_the_last_one_given():
    class Counting(set):
        asked = 0

        def __contains__(self, name):
            self.asked += 1
            return super().__contains__(name)

    names = ToolNames()
    names._taken = taken = Counting({"a__b_3"})
    flat = [names.flat("a" + "_" * i, "b") for i in range(300)]
    assert flat[:4] == ["a__b", "a__b_2", "a__b_4", "a__b_5"]
    assert len(set(flat)) == 300 and taken.asked <= 3 * 300


@pytest.mark.parametrize("wrong", [5, ["a"], {"a": 1}, False])
def test_a_namespace_that_is_no_text_is_refused_at_its_place(wrong):
    call = {"type": "function_call", "call_id": "c", "namespace": wrong, "name": "b"}
    items = [{"role": "user", "content": "w1"}, call]
    with pytest.raises(ApiError, match=r"input\[1\]\.namespace must be text") as exc:
        responses.parse_responses_request({"input": items}, "m")
    assert exc.value.param == "input"


@pytest.mark.parametrize("none", ["", None])
def test_an_empty_namespace_of_a_call_is_none(none):
    call = {"type": "function_call", "namespace": none, "name": "b", "arguments": "{}"}
    items = [{"role": "user", "content": "w1"}, call]
    [_, turn] = parsed([group("a", tool("b"))], items).chat.messages
    assert turn["tool_calls"][0]["function"]["name"] == "b"


def test_the_namespace_of_a_call_is_read():
    call = {"type": "function_call", "call_id": "c", "namespace": "a", "name": "b"}
    assert list(ignored_fields({"input": [call]}, RESPONSES)) == []


@pytest.mark.parametrize(
    "tools, said",
    [
        ([{"type": "namespace", "name": "a"}], "tools[0].tools must be a list"),
        ([group("", tool("b"))], "tools[0].name must be a name"),
        ([group("a", {"type": "function"})], "tools[0].tools[0].name must be a name"),
        ([group("a", tool("b"), group("c"))], "tools[0].tools[1] has the type"),
        ([group("a", {"type": "custom", "name": "b"})], "takes function tools, alone"),
        ([group("a", {"type": "web_search"})], "tools[0].tools[0] has the type 'web"),
        ([tool("a"), {"type": "file_search"}], "tools[1] has the type 'file_search'"),
        ([{"type": "local_shell"}], "takes function tools, alone or in a namespace"),
        (
            [group("a", tool("b", parameters={"required": 1}))],
            "tools[0].tools[0].parameters.required must be a list of names",
        ),
        (
            [group("a", tool("b", defer_loading=True))],
            "tools[0].tools[0].defer_loading: true is not supported",
        ),
        (
            [group("a", tool("b")), group("a", tool("c"), tool("b"))],
            "tools[1].tools[1] is the second tool 'b' of the namespace 'a'",
        ),
    ],
)
@pytest.mark.parametrize("choice", ["auto", "none"])
def test_what_a_group_may_not_hold_is_refused_at_its_place(tools, said, choice):
    body = {"input": "w1", "tools": tools, "tool_choice": choice}
    with pytest.raises(ApiError) as exc:
        responses.parse_responses_request(body, "m")
    assert said in exc.value.message and exc.value.param == "tools"


def test_a_group_can_be_declared_in_parts():
    assert names([group("a", tool("b")), group("a", tool("c"))]) == ["a__b", "a__c"]


def test_the_fields_of_a_group_and_of_a_call_are_known_only_there():
    message = {"type": "message", "role": "user", "content": "w1", "namespace": "a"}
    odd = tool("b", tools=[{"defer_loading": True}])
    body = {"input": [message], "tools": [odd]}
    responses.parse_responses_request(body, "m")
    ignored = [path for path, _ in ignored_fields(body, RESPONSES)]
    assert ignored == ["input[].namespace", "tools[].tools"]


def test_the_web_search_that_agents_offer_is_left_out_and_named():
    search = {"type": "web_search", "external_web_access": True}
    assert names([tool("run"), search]) == ["run"]
    assert parsed([search]).chat.tools is None
    [(path, why)] = ignored_fields({"tools": [tool("run"), search]}, RESPONSES)
    assert path == "tools[].type" and "no web search" in why
    grouped = {"tools": [group("a", tool("b", strict=True), description="c")]}
    assert [path for path, _ in ignored_fields(grouped, RESPONSES)] == [
        "tools[].tools[].strict"
    ]


def test_the_types_of_the_openai_sdk_take_a_call_in_a_group():
    from openai.types.responses import NamespaceTool, Response

    response = Response.model_validate(answered(30)[-1]["response"])
    [call], [_, demo] = response.output, response.tools
    assert (call.namespace, call.name) == ("demo", "weather")
    assert (demo.type, demo.name, demo.tools[0].name) == (
        "namespace",
        "demo",
        "weather",
    )
    assert set(NamespaceTool.model_fields) <= RESPONSES["tools"][1]["namespace"].keys()

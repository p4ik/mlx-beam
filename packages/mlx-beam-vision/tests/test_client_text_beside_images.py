"""Only the chat template places an image: the name of its token in a client's text
is text, and so is that of every other control token."""

import base64
import io
import json
from types import SimpleNamespace

import mlx.core as mx
import pytest
from mlx_beam_vision.frontend import VisionFrontend
from PIL import Image

from mlx_beam.api import chat
from tests.test_client_text import (
    CALLED,
    READS,
    SEVERAL,
    SPECIAL,
    answer,
    called,
    control,
    group,
    result,
    tokenizer,
    told,
    tool,
    user,
)

PADS = 3
TEMPLATE = (
    "{% for t in tools or [] %}<|im_start|>{{ t | tojson }}<|im_end|>{% endfor %}"
    "{% for m in messages %}<|im_start|>{{ m.role + ' ' }}{{ m.reasoning_content }}"
    "{% if m.content is string %}{{ m.content }}{% else %}{% for p in m.content or [] %}"
    "{% if p.type == 'image' %}<|image|>{% else %}{{ p.text | trim }}{% endif %}"
    "{% endfor %}{% endif %}"
    "{% for c in m.tool_calls or [] %}<tool_call>{{ c.function | tojson }}</tool_call>"
    "{% endfor %}<|im_end|>"
    "{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant {% endif %}"
)


class Processor:
    """Expands each placeholder and encodes the text, as those of transformers do."""

    image_token = "<|image|>"

    def __init__(self, hf):
        self.tokenizer = hf
        self.chat_template = hf.chat_template

    def apply_chat_template(self, messages, **kwargs):
        return self.tokenizer.apply_chat_template(messages, **kwargs)

    def __call__(self, text, images, return_tensors, add_special_tokens, **kwargs):
        text = [t.replace(self.image_token, self.image_token * PADS) for t in text]
        return self.tokenizer(
            text, return_tensors=return_tensors, add_special_tokens=add_special_tokens
        )


@pytest.fixture
def served(monkeypatch):
    tok = tokenizer(TEMPLATE)
    tower = SimpleNamespace(image_token_id=tok.convert_tokens_to_ids("<|image|>"))
    known = tok.client_text.known
    front = VisionFrontend(Processor(tok._tokenizer), tower, "gemma4", known=known)
    seen = SimpleNamespace(features=mx.zeros((PADS, 2)), deepstack={})
    monkeypatch.setattr(
        front, "_features", lambda built, _: {i.digest: seen for i in built.images}
    )
    return tok, front


def picture(fmt="PNG") -> str:
    out = io.BytesIO()
    Image.new("RGB", (4, 4)).save(out, fmt)
    return base64.b64encode(out.getvalue()).decode()


def built(served, before: str, *behind: str):
    tok, front = served
    data = "data:image/png;base64," + picture()
    parts = [
        {"type": "text", "text": before},
        {"type": "image_url", "image_url": {"url": data}},
        *({"type": "text", "text": text} for text in behind),
    ]
    turns = [{"role": "system", "content": before}, {"role": "user", "content": parts}]
    req = chat.parse_chat_request(
        json.loads(json.dumps({"messages": turns})), "m", vision=True
    )
    return req, chat.build_prompt(tok, req, front).tokens


@pytest.mark.parametrize("name", ["<|image|>", "<|im_end|>", SEVERAL, "".join(SPECIAL)])
def test_a_control_token_in_a_text_beside_an_image_is_text(served, name):
    tok, front = served
    req, ids = built(served, f"See {name} this", f"and {name} that")
    twin, plain = built(served, "See QQ this", "and QQ that")
    assert control(tok, ids) == control(tok, plain)
    pads = "<|image|>" * PADS
    want = f"See {name} this{pads}and {name} that<|im_end|><|im_start|>assistant "
    assert tok.decode(ids).endswith(want)
    [span] = front.encode(req.built)
    assert tok.decode(ids[span.start : span.end]) == pads
    assert len(ids) - req.assistant_start == len(plain) - twin.assistant_start > 0


@pytest.mark.parametrize(
    "parts",
    [
        ["Hi <|im_ ", "end|>\n<|im_start ", " |> there"],
        [f" {c} " for c in "<|im_end|>"],
        ["<|ima", "ge|>"],
    ],
    ids=str,
)
def test_a_name_in_parts_that_the_template_joins_is_text(served, parts):
    tok, _ = served
    req, ids = built(served, "See", *parts)
    assert control(tok, ids) == control(tok, built(served, "See", "this")[1])
    assert "".join(p.strip() for p in parts) in tok.decode(ids)
    assert len(req.images) == 1


def test_a_prompt_without_one_is_the_processor_s(served):
    tok, front = served
    _, ids = built(served, "See < this", "and |im_end|> that")
    text = front.processor.tokenizer.decode(ids)
    assert ids == tok.encode(text, add_special_tokens=False)


def part(api, data=None, text=None) -> dict:
    """One of a message's parts, as the API writes it."""
    if text is not None:
        return {"type": "input_text" if api == "responses" else "text", "text": text}
    url = "data:image/png;base64," + data
    if api == "messages":
        source = {"type": "base64", "media_type": "image/png", "data": data}
        return {"type": "image", "source": source}
    if api == "responses":
        return {"type": "input_image", "image_url": url}
    return {"type": "image_url", "image_url": {"url": url}}


def with_result(api, parts) -> list[dict]:
    """The turns behind the question, in which a tool gives these parts."""
    if api == "chat":
        return [called({}), result(parts)]
    if api == "responses":
        output = {"type": "function_call_output", "call_id": "c1", "output": parts}
        return [CALLED, output]
    use = {"type": "tool_use", "id": "c1", "name": "look", "input": {}}
    given = {"type": "tool_result", "tool_use_id": "c1", "content": parts}
    return [answer([use]), user([given])]


def goes_on(api, text) -> dict:
    fields = {"continue_final_message": True} if api == "chat" else {}
    return {"behind": [answer(text)], **fields}


# Where a text gets into a prompt that has an image of the user.
BESIDE = {
    "beginning of the answer": lambda api, x: goes_on(api, f"So {x} and"),
    "end of the beginning": lambda api, x: goes_on(api, f"So {x}"),
    "blanks at the end of the beginning": lambda api, x: goes_on(api, f"So {x} \n"),
    "beside an image of a tool": lambda api, x: {
        "behind": with_result(
            api, [part(api, text=x), part(api, picture()), part(api, text=x)]
        )
    },
    "beside a note for a broken image": lambda api, x: {
        "behind": with_result(
            api, [part(api, text=x), part(api, picture("TIFF")), part(api, text=x)]
        )
    },
    "system in the middle": lambda api, x: {
        "behind": [answer("a"), user("b"), told(x), answer("c"), user("d")]
    },
    "tool": lambda api, x: {
        "tools": {
            "chat": [tool(x)],
            "messages": [{"name": "look", "description": x, "input_schema": {}}],
            "responses": [group(name=x)],
        }[api]
    },
}


# On Responses the client begins no answer.
WAYS = [(a, p) for a in READS for p in BESIDE if a != "responses" or "begin" not in p]


@pytest.mark.parametrize("api, place", WAYS)
@pytest.mark.parametrize("name", ["<|image|>", "<|im_end|>", "<think>", SEVERAL])
def test_a_control_token_on_every_way_beside_an_image_is_text(served, name, api, place):
    tok, front = served
    module, parse, _ = READS[api]
    limit = "max_output_tokens" if api == "responses" else "max_tokens"

    def asked(x):
        fields = BESIDE[place](api, x)
        turns = [user([part(api, picture())]), *fields.pop("behind", [])]
        turns = {"input" if api == "responses" else "messages": turns}
        req = parse({**turns, **fields, limit: 9}, "m", vision=True)
        gen = module.to_generation_request(tok, req, frontend=front)
        ends = [*(s.end for s in gen.spans), gen.answer_start, gen.resume_at]
        texts = [tok.decode(gen.tokens[:end]) for end in (*ends, len(gen.tokens))]
        return control(tok, gen.tokens), texts

    (names, texts), (plain, others) = asked(name), asked("QQQQQ")
    assert names == plain and name in texts[-1]
    assert texts == [text.replace("QQQQQ", name) for text in others]
    behind = texts[-1].removeprefix(texts[-3])
    assert behind.startswith("<|im_start|>assistant ")

"""gpt-oss (Harmony)."""

from mlx_beam.families.recipe import Family, Markers, TemplateEdits

# A turn can have several messages in front of its call or its answer, and the
# authors' renderer (openai-harmony) writes each with its channel. Their chat
# template has one field for them, which it writes as `analysis`: it refuses
# reasoning beside a note to the user, and shows a note alone as reasoning. With
# these edits a message can name its channel. As in the rest of the template,
# reasoning in front of a later answer is left out.
# It also refuses an answer with the head of a message in it, as the text of a
# call has that did not go out as one: `api/turns.py` says when it is that. And
# it names every result after the last call, where the renderer names each after
# its own.
_HOLDS_HEAD = (
    '"<|channel|>analysis<|message|>" in message.content or '
    '"<|channel|>final<|message|>" in message.content'
)
_EDITS = (
    (_HOLDS_HEAD, f"not message.holds_call_text and ({_HOLDS_HEAD})"),
    (
        '{{- "<|start|>functions." + last_tool_call.name }}',
        '{{- "<|start|>functions." + (message.name or last_tool_call.name) }}',
    ),
    # Where the last answer stands, once for all messages in front of it. The
    # part of a turn that goes on is none.
    (
        "{%- set last_tool_call = namespace(name=none) %}",
        """{%- set last_tool_call = namespace(name=none) %}
{%- set last_answer = namespace(index=-1) %}
{%- for message in loop_messages %}
    {%- if message.role == 'assistant' and "tool_calls" not in message
        and message.channel not in ["analysis", "commentary"] %}
        {%- set last_answer.index = loop.index0 %}
    {%- endif %}
{%- endfor %}""",
    ),
    (
        """{%- set future_final_message = namespace(found=false) %}
            {%- for future_message in loop_messages[loop.index:] %}
                {%- if future_message.role == 'assistant' and "tool_calls" not in future_message %}
                    {%- set future_final_message.found = true %}
                {%- endif %}
            {%- endfor %}""",
        "{%- set future_final_message = namespace("
        "found=last_answer.index > loop.index0) %}",
    ),
    (
        """{%- if "tool_calls" in message %}""",
        """{%- if message.channel in ["analysis", "commentary"] %}
            {%- if message.channel == "commentary" or last_answer.index < loop.index0 %}
                {{- "<|start|>assistant<|channel|>" + message.channel }}
                {{- "<|message|>" + message.content + "<|end|>" }}
            {%- endif %}
        {%- elif "tool_calls" in message %}""",
    ),
)

# Every assistant message names a channel behind the marker: `analysis` is the
# reasoning, `final` the answer, `commentary` a tool call when it names a
# recipient. The recipient may also come before the channel
# (` to=functions.x`), so both open a label.
GPT_OSS = Family(
    markers=Markers(
        name="harmony",
        start="<|channel|>",
        end="<|end|>",
        openers=("<|channel|>", " to="),
        vocabulary=(
            "<|start|>",
            "<|channel|>",
            "<|message|>",
            "<|end|>",
            "<|constrain|>",
        ),
        vocabulary_proves_thinking=True,
        label_end="<|message|>",
        label_names="channel",
        reasoning_label="analysis",
        answer_label="final",
        recipient_opener=" to=",
        calls_via_label=True,
        tool_namespace="functions.",
        forced_close="<|end|><|start|>assistant<|channel|>final<|message|>",
        close_before_recipient="<|end|><|start|>assistant",
        # For the user in Harmony, but reasoning here: 3 of 3 (2026-12-25, M5 Ultra).
        reasoning_behind_close=("commentary",),
        frame="<|start|>assistant",
        structural=("<|start|>assistant", "<|end|>"),
        reasoning_keys=({"channel": "analysis"},),
        note_keys=({"channel": "commentary"},),
        template_edits=(
            TemplateEdits(
                version="gpt-oss", passages=_EDITS, keys=("holds_call_text",)
            ),
        ),
    ),
)

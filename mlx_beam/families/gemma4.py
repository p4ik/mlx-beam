"""Gemma 4."""

from mlx_beam.families.recipe import Family, KVBits, Markers, TemplateEdits

# The authors' loops over the messages in front of one or behind it go on to the
# last one when they have what they look for: a loop of many turns with a call
# each takes time in step with their square. The edits end these loops there.
_CALL_RESULTS = "{%- set ns_tool_scan.stopped = true -%}"
_NEXT_ROLE = "{%- set next_nt.found = true -%}"
_LAST_ROLE = "{%- set prev_nt.found = true -%}"


def _ended(passage: str) -> tuple[str, str]:
    return passage, passage + "{%- break -%}"


# A turn can go on with a message of its own: text, then a call. The authors'
# chat template ends the turn behind each and writes reasoning beside a call
# only. Their version of 2026-07-09 goes on with the turn, writes the reasoning,
# and ends a turn behind a result when another role follows; these edits bring
# all three to the earlier one, which conversions carry.
_EARLIER = (
    _ended(_CALL_RESULTS),
    _ended(_LAST_ROLE),
    (
        "{%- if thinking_text and loop.index0 > ns_turn.last_user_idx and "
        "message.get('tool_calls') -%}",
        "{%- if thinking_text and loop.index0 > ns_turn.last_user_idx -%}",
    ),
    (
        """{%- if ns.prev_message_type == 'tool_call' and not ns_tr_out.flag -%}
            {{- '<|tool_response>' -}}
        {%- elif not (ns_tr_out.flag and not has_content) -%}""",
        """{%- set next_nt = namespace(role=None) -%}
        {%- for j in range(loop.index0 + 1, loop_messages | length) -%}
            {%- if loop_messages[j]['role'] != 'tool' -%}
                {%- set next_nt.role = loop_messages[j]['role'] -%}
                {%- break -%}
            {%- endif -%}
        {%- endfor -%}
        {%- if ns.prev_message_type == 'tool_call' and not ns_tr_out.flag -%}
            {{- '<|tool_response>' -}}
        {%- elif role == 'model' and next_nt.role == 'assistant'
            and (not message.get('tool_calls') or ns_tr_out.flag) -%}
        {%- elif not (ns_tr_out.flag and not has_content and next_nt.role is none) -%}""",
    ),
)
_LATER = (_ended(_CALL_RESULTS), _ended(_NEXT_ROLE))

# The marker opens a channel, the label up to the line end names it. The
# template's own strip_thinking cuts every channel whatever its label, and the
# model writes the label as more than one token (`thought` after the template,
# ` thought` when it opens the channel itself after a tool response).
GEMMA4 = Family(
    model_types=("gemma4", "gemma4_text", "gemma4_unified"),
    # KL 0.0005 to the answer without, for one token behind 2,936; with a long context
    # nothing is measured (26B-A4B at 4 bit, 2026-09-18, M4 Pro).
    kv_bits=KVBits(bits=8, released=False),
    markers=Markers(
        name="channel",
        start="<|channel>",
        end="<channel|>",
        openers=("<|channel>",),
        vocabulary=("<|channel>", "<channel|>"),
        label_end="\n",
        # The model writes the channel's head without a masked opener.
        can_mask_opener=False,
        template_edits=(
            TemplateEdits(version="Gemma 4, before 2026-07-09", passages=_EARLIER),
            TemplateEdits(version="Gemma 4, 2026-07-09", passages=_LATER),
        ),
    ),
)

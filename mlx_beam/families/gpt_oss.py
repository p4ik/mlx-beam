"""gpt-oss (Harmony)."""

from mlx_beam.families.recipe import Family, Markers

# Every assistant message names a channel behind the marker: `analysis` is the
# reasoning, `final` the answer, `commentary` a tool call when it names a
# recipient. The recipient may also come before the channel
# (` to=functions.x`), so both open a label.
GPT_OSS = Family(
    name="gpt_oss",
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
        frame="<|start|>assistant",
        structural=("<|start|>assistant", "<|end|>"),
    ),
)

"""Muse (ATEM)."""

from mlx_beam.families.recipe import Family, Markers

# The message frame of gpt-oss without channels. The recipient behind
# `<|start|>assistant` says what follows: `self` is the reasoning, a tool's
# name a call, none or `user` the answer, `commentary` a note to the user
# before or between the calls.
MUSE = Family(
    markers=Markers(
        name="muse",
        start=" to=",
        end="<|eom|>",
        openers=(" to=",),
        vocabulary=("<|start|>", "<|message|>", "<|eom|>", "<|eot|>"),
        vocabulary_without=("<|channel|>",),
        vocabulary_proves_thinking=True,
        label_end="<|message|>",
        label_names="recipient",
        reasoning_label="self",
        recipient_opener=" to=",
        readers=("", "user", "commentary"),
        calls_via_label=True,
        # Only the end of the head says whether the recipient reasons.
        can_mask_opener=False,
        forced_close="<|eom|><|start|>assistant to=user<|message|>",
        close_before_recipient="<|eom|><|start|>assistant",
        frame="<|start|>assistant",
        structural=("<|start|>assistant", "<|message|>", "<|eom|>"),
        reasoning_keys=({"recipient": "self"},),
        # Muse 1.0 has no name of its own for a note.
        note_keys=(
            {"recipient": "commentary"},
            {"recipient": "user", "end_turn": False},
        ),
        # Upstream's parser opens a call at its block, not at the recipient
        # (VENDORED.md, marker families).
        parser_instead_of=(("muse_spark", "atem"),),
    ),
)

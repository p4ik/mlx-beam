"""Gemma 4."""

from mlx_beam.families.recipe import Family, Markers

# The marker opens a channel, the label up to the line end names it. The
# template's own strip_thinking cuts every channel whatever its label, and the
# model writes the label as more than one token (`thought` after the template,
# ` thought` when it opens the channel itself after a tool response).
GEMMA4 = Family(
    name="gemma4",
    markers=Markers(
        name="channel",
        start="<|channel>",
        end="<channel|>",
        openers=("<|channel>",),
        vocabulary=("<|channel>", "<channel|>"),
        label_end="\n",
        # The model writes the channel's head without a masked opener.
        can_mask_opener=False,
    ),
)

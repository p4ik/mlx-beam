"""The recipes of the model families, one file per family. Code outside gets a
recipe by what it knows about the model and asks it for a capability."""

from __future__ import annotations

from mlx_beam.families import gemma4, glm4_moe_lite, gpt_oss, muse, qwen3_5, qwen4
from mlx_beam.families.recipe import (
    DecodeBuffer,
    Family,
    KVBits,
    Markers,
    TemplateEdits,
)

__all__ = [
    "DecodeBuffer",
    "Family",
    "KVBits",
    "Markers",
    "TemplateEdits",
    "by_model_type",
    "edit_template",
    "frame_markers",
    "has_ngram_table",
    "ngram_table_paths",
    "think_markers",
]

# In the order a vocabulary is searched for their markers.
_FAMILIES = (
    gemma4.GEMMA4,
    glm4_moe_lite.GLM4_MOE_LITE,
    gpt_oss.GPT_OSS,
    muse.MUSE,
    qwen3_5.QWEN3_5,
    qwen4.QWEN4,
)


def by_model_type(model_type: object) -> Family | None:
    """The recipe for a checkpoint's `model_type`; None for a model without."""
    if not isinstance(model_type, str):
        return None
    return {t: f for f in _FAMILIES for t in f.model_types}.get(model_type)


def _in_vocabulary(vocabulary) -> list[Markers]:
    return [
        family.markers
        for family in _FAMILIES
        if family.markers is not None
        and all(t in vocabulary for t in family.markers.vocabulary)
        and not any(t in vocabulary for t in family.markers.vocabulary_without)
    ]


def think_markers(vocabulary) -> Markers | None:
    """The markers of the reasoning that the vocabulary's control tokens show."""
    return next(iter(_in_vocabulary(vocabulary)), None)


def frame_markers(vocabulary) -> Markers | None:
    """The markers of the family whose message frame the vocabulary shows. A
    vocabulary can hold the block of one family and the frame of another."""
    return next((m for m in _in_vocabulary(vocabulary) if m.frame), None)


def edit_template(markers: Markers, template: str) -> tuple[str, TemplateEdits | None]:
    """The chat template with the family's edits for this version of it, and the
    edits; as it is, and None, when it is not the authors' own in the passages
    they change."""
    for edits in markers.template_edits:
        if all(template.count(passage) == 1 for passage, _ in edits.passages):
            for passage, edited in edits.passages:
                template = template.replace(passage, edited)
            return template, edits
    return template, None


def has_ngram_table(package: str) -> bool:
    """Whether models of this package have an n-gram table that can stay on
    disk."""
    return any(package in family.ngram_table_packages for family in _FAMILIES)


def ngram_table_paths() -> tuple[str, ...]:
    """Where the tensors of a decoder layer's n-gram table are, for every
    family that has one."""
    return tuple(f.ngram_table_path for f in _FAMILIES if f.ngram_table_packages)

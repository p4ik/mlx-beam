"""The recipes of the model families, one file per family. Code outside gets a
recipe by what it knows about the model and asks it for a capability."""

from __future__ import annotations

from mlx_beam.families.qwen4 import QWEN4
from mlx_beam.families.recipe import Family

__all__ = [
    "Family",
    "by_model_type",
    "by_name",
    "has_ngram_table",
    "ngram_table_paths",
]

_FAMILIES = (QWEN4,)


def by_name(name: str) -> Family:
    """The recipe of that name, for the family's own files; KeyError for
    another name."""
    return {family.name: family for family in _FAMILIES}[name]


def by_model_type(model_type: object) -> Family | None:
    """The recipe for a checkpoint's `model_type`; None for a model without."""
    return {t: f for f in _FAMILIES for t in f.model_types}.get(model_type)


def has_ngram_table(package: str) -> bool:
    """Whether models of this package have an n-gram table that can stay on
    disk."""
    return any(package in family.ngram_table_packages for family in _FAMILIES)


def ngram_table_paths() -> tuple[str, ...]:
    """Where the tensors of a decoder layer's n-gram table are, for every
    family that has one."""
    return tuple(f.ngram_table_path for f in _FAMILIES if f.ngram_table_packages)

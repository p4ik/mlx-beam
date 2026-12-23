"""The recipes of the model families, one file per family. Code outside gets a
recipe by what it knows about the model and asks it for a capability."""

from __future__ import annotations

from mlx_beam.families.qwen4 import QWEN4
from mlx_beam.families.recipe import Family

__all__ = ["Family", "by_model_type", "by_name", "has_ngram_table"]

_FAMILIES = (QWEN4,)


def by_name(name: str) -> Family:
    """The recipe of that name, for the family's own files; KeyError for
    another name."""
    return {family.name: family for family in _FAMILIES}[name]


def by_model_type(model_type: object) -> Family | None:
    """The recipe for a checkpoint's `model_type`; None for a model without."""
    return next((f for f in _FAMILIES if model_type in f.model_types), None)


def has_ngram_table(package: str) -> bool:
    """Whether models of this package have an n-gram table that can stay on
    disk."""
    return any(package in family.ngram_table_packages for family in _FAMILIES)

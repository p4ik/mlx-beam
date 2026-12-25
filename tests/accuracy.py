"""Is a kernel as accurate as the step it replaces? Both are held to the exact
result in float64, on the same inputs.

Two errors per output row: its L2 distance from the exact row, relative to
that row, and its largest single element error, relative to the RMS of the
row. Three numbers over the rows of a case decide:

* `median` of the L2 errors: the usual rounding. One bfloat16 rounding too
  many shows here.
* `p99` of the L2 errors: rows that go wrong now and then, such as a row that
  gets other experts.
* `worst` element error: one wrong element in a long row, such as a tail that
  a kernel leaves out. The L2 error of the row hides it.

A NaN or an infinity has no error with a size. The kernel may have a wrong one only
where the step has it too, and such rows are left out of the three numbers.

MLX shortens float32 products on some GPUs. The step is therefore also taken
in full float32, or its error there would hide that of the kernel.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable, Mapping, Sequence
from typing import NamedTuple

import mlx.core as mx
import numpy as np

# How much larger each number may be than that of the replaced step. Two draws of
# one form over 512 rows differ by at most 1.11, 1.19 and 1.94 in 99 of 100 pairs
# (2026-12-24, M5 Ultra, CPU); one bfloat16 rounding more gives a median of 1.2.
MARGIN = {"median": 1.12, "p99": 1.2, "worst": 2.0}
# Below this error a form counts as exact: 1/256 of a bfloat16 rounding, which
# then changes at most one in 256 of the values it is rounded to.
NEGLIGIBLE = 2.0**-16
# Calls that are evaluated together, for speed (placeholder).
_TOGETHER = 64
# The values of MLX_ENABLE_TF32; 1 is MLX's default. tests/conftest.py says what it
# costs on a GPU with Neural Accelerators.
FULL_PRODUCTS, SHORT_PRODUCTS = 0, 1

Arrays = Mapping[str, mx.array]
Exact = Mapping[str, np.ndarray]
Form = Callable[..., Arrays]


class RowErrors(NamedTuple):
    """The L2 and the largest element error of each row, both infinite where `broken`
    has a value of the row: one whose error has no size."""

    l2: np.ndarray
    peak: np.ndarray
    broken: np.ndarray  # [rows, values]

    @classmethod
    def join(cls, parts: Sequence[RowErrors]) -> RowErrors:
        return cls(*map(np.concatenate, zip(*parts, strict=True)))

    def at(self, rows: np.ndarray) -> RowErrors:
        return RowErrors(*(part[rows] for part in self))


class Errors(NamedTuple):
    """The errors of one output over the rows of a case."""

    median: float
    p99: float
    worst: float

    @classmethod
    def of(cls, rows: RowErrors) -> Errors:
        # `higher`: no value between a row that is wrong and one that is not.
        p99 = np.quantile(rows.l2, 0.99, method="higher")
        return cls(float(np.median(rows.l2)), float(p99), float(rows.peak.max()))


def to_float64(x: mx.array) -> np.ndarray:
    """The values of `x`, unchanged: NumPy has no bfloat16."""
    return np.array(x.astype(mx.float32)).astype(np.float64)


def row_errors(got: np.ndarray, exact: np.ndarray) -> RowErrors:
    """The errors of each row (the last axis). Broken are a value that is a NaN or an
    infinity in one of the two alone, or another one than in the exact row, and
    anything but a zero where all of the exact row is zero."""
    if got.shape != exact.shape:
        raise ValueError(f"{got.shape} values against {exact.shape} exact ones")
    got, exact = (x.reshape(-1, x.shape[-1]) for x in (got, exact))
    finite = np.isfinite(exact)
    alike = (got == exact) | (np.isnan(got) & np.isnan(exact))
    broken = np.where(finite, ~np.isfinite(got), ~alike)
    rms = np.sqrt((np.where(finite, exact, 0.0) ** 2).mean(-1))
    is_zero = finite.all(-1) & (rms == 0)
    broken |= is_zero[:, None] & (got != 0)
    counts = finite & ~broken
    difference = np.where(counts, got, 0.0) - np.where(counts, exact, 0.0)
    # Without a value that has a size there is no error to divide.
    scale = np.where(rms == 0, 1.0, rms)
    l2 = np.sqrt((difference**2).mean(-1)) / scale
    peak = np.abs(difference).max(-1) / scale
    is_broken = broken.any(-1)
    l2[is_broken] = peak[is_broken] = np.inf
    return RowErrors(l2, peak, broken)


def shortfalls(kernel: Errors, plain: Errors) -> list[str]:
    """Where the kernel is less accurate than the step it replaces."""
    found = []
    for name, margin in MARGIN.items():
        allowed = max(getattr(plain, name) * margin, NEGLIGIBLE)
        if not getattr(kernel, name) <= allowed:
            found.append(f"{name} {getattr(kernel, name):.2e}, allowed {allowed:.2e}")
    return found


def worse_rows(kernel: RowErrors, plain: RowErrors) -> list[str]:
    """Where the kernel is less accurate than the step it replaces, on the same rows."""
    counted = ~plain.broken.any(-1)
    if not counted.any():
        raise ValueError("the step has a broken value in every row")
    found = shortfalls(Errors.of(kernel.at(counted)), Errors.of(plain.at(counted)))
    if broken := int((kernel.broken & ~plain.broken).sum()):
        found.append(f"{broken} broken values that the step does not have")
    return found


def errors_by_row(
    forms: Mapping[str, Form],
    exact: Callable[..., Exact],
    calls: list[tuple[mx.array, ...]],
    products: Sequence[int] = (FULL_PRODUCTS, SHORT_PRODUCTS),
) -> dict[tuple[str, int, str], RowErrors]:
    """The errors of every row of all `calls`: for each form, each value of
    MLX_ENABLE_TF32 in `products` and each output. Every input and output has
    the batch as its first axis. The exact form gets the values that the forms
    get: a rounding of the inputs is nobody's error."""
    found: dict[tuple[str, int, str], list[RowErrors]] = {}
    for start in range(0, len(calls), _TOGETHER):
        some = calls[start : start + _TOGETHER]
        # The forms run in the shape of each call, the exact one on all at once.
        with np.errstate(invalid="ignore"):  # NaN inputs give NaN outputs
            truth = exact(*(_joined(xs) for xs in zip(*some, strict=True)))
        for (form, run), setting in itertools.product(forms.items(), products):
            with mx.config.scoped_update(MLX_ENABLE_TF32=setting):
                outputs = [run(*inputs) for inputs in some]
                mx.eval(outputs)
            for name in outputs[0].keys() | truth.keys():
                errors = row_errors(_joined([o[name] for o in outputs]), truth[name])
                found.setdefault((form, setting, name), []).append(errors)
    return {key: RowErrors.join(parts) for key, parts in found.items()}


def _joined(arrays: Sequence[mx.array]) -> np.ndarray:
    return np.concatenate([to_float64(x) for x in arrays])


def measure(
    form: Form,
    exact: Callable[..., Exact],
    calls: list[tuple[mx.array, ...]],
    products: int = SHORT_PRODUCTS,
) -> dict[str, Errors]:
    """The errors of each output of `form` over the rows of all `calls`."""
    by_row = errors_by_row({"": form}, exact, calls, [products])
    return {name: Errors.of(errors) for (_, _, name), errors in by_row.items()}


def less_accurate(
    kernel: Form,
    plain: Form,
    exact: Callable[..., Exact],
    calls: list[tuple[mx.array, ...]],
) -> dict[str, list[str]]:
    """The outputs in which `kernel` is less accurate than `plain`, the step it
    replaces, and by how much, with full and with short float32 products.
    Empty: the kernel may take its place."""
    by_row = errors_by_row({"kernel": kernel, "plain": plain}, exact, calls)
    found = {
        f"{name}, MLX_ENABLE_TF32={setting}": worse_rows(
            errors, by_row["plain", setting, name]
        )
        for (form, setting, name), errors in by_row.items()
        if form == "kernel"
    }
    return {output: parts for output, parts in found.items() if parts}

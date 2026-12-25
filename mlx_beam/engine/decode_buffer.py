"""How much work one GPU command buffer of a decode step holds: what the operator
sets in MLX's environment, else what beam chose for the model, else MLX's own
limits."""

from __future__ import annotations

import os
import re
from dataclasses import fields
from typing import Any

from mlx_beam.choice import Choice
from mlx_beam.families import DecodeBuffer

# MLX's names. The second counts millions of elements, not MB.
LIMITS = "MLX_MAX_OPS_PER_BUFFER", "MLX_MAX_MB_PER_BUFFER"
MLX = Choice(None, "mlx")
# The most a package may name is what was measured: both limits with this much cache
# (Qwen4 35B-A3B at 4 bit, 2026-12-24, M5 Ultra). Above it the copies of the KV cache
# can cost more than they bring; measure before you raise one.
MOST = DecodeBuffer(operations=200, elements=200, kv_bytes=4951 << 20)


def limits_of_the_environment() -> dict[str, int]:
    """The limits the operator set. MLX takes the digits a text begins with, 0 for
    none, and 32 bits of them: a text that says another number is an error."""
    told = {name: os.environ[name] for name in LIMITS if name in os.environ}
    for name, text in told.items():
        if not re.fullmatch("[0-9]+", text) or int(text) >= 2**31:
            raise ValueError(f"{name} must be a whole number below 2**31, not {text!r}")
    return {name: int(text) for name, text in told.items()}


def read_limits(named: object) -> DecodeBuffer:
    """The limits a package names; ValueError for what are none. A field more can
    change what the others mean."""
    names = [f.name for f in fields(DecodeBuffer)]
    if not isinstance(named, dict) or sorted(named) != sorted(names):
        raise ValueError(f"needs {', '.join(names)}, and nothing else")
    for name, value in named.items():
        lowest = 0 if name == "kv_bytes" else 1
        if type(value) is not int or value < lowest:
            raise ValueError(f"{name} must be a whole number from {lowest} on")
        if value > (most := getattr(MOST, name)):
            raise ValueError(f"{name} is above {most}, the most that was measured")
    return DecodeBuffer(**named)


class DecodeBuffers:
    def __init__(self, choice: Choice = MLX):
        self._set = limits_of_the_environment()
        self._source = choice.source
        self._chosen, self._kv_bytes = {}, None
        if (buffer := choice.value) is not None:
            values = zip(LIMITS, (buffer.operations, buffer.elements), strict=True)
            self._chosen = {name: v for name, v in values if name not in self._set}
            self._kv_bytes = buffer.kv_bytes if self._chosen else None
        self._now = self._chosen

    @property
    def is_mlx(self) -> bool:
        """Whether no step ever gets other limits than MLX has."""
        return not self._chosen

    def __call__(self, kv_bytes: int) -> dict[str, int]:
        """MLX's configuration for a step over caches of this size."""
        fits = self._chosen and kv_bytes <= self._kv_bytes
        self._now = self._chosen if fits else {}
        return self._now

    def describe(self) -> dict[str, Any]:
        """The limits of the last step and where they are from. Those of MLX
        depend on the device and are not told: to read them before MLX has worked
        would change them."""
        now, told = self._now, {}
        for name in LIMITS:
            if name in self._set:
                told[name] = {"value": self._set[name], "source": "environment"}
            elif name in now:
                told[name] = {"value": now[name], "source": self._source}
            else:
                told[name] = {"value": None, "source": "mlx"}
        # Above it the chosen limits do not hold.
        told["up_to_kv_bytes"] = self._kv_bytes
        return told

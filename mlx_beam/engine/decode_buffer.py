"""How much work one GPU command buffer of a decode step holds: what the operator
sets in MLX's environment, else what the model family is known to gain from, else
MLX's own limits."""

from __future__ import annotations

import os
import re
from typing import Any

from mlx_beam.families import DecodeBuffer

# MLX's names. The second counts millions of elements, not MB.
LIMITS = "MLX_MAX_OPS_PER_BUFFER", "MLX_MAX_MB_PER_BUFFER"


def limits_of_the_environment() -> dict[str, int]:
    """The limits the operator set. MLX takes the digits a text begins with, 0 for
    none, and 32 bits of them: a text that says another number is an error."""
    told = {name: os.environ[name] for name in LIMITS if name in os.environ}
    for name, text in told.items():
        if not re.fullmatch("[0-9]+", text) or int(text) >= 2**31:
            raise ValueError(f"{name} must be a whole number below 2**31, not {text!r}")
    return {name: int(text) for name, text in told.items()}


class DecodeBuffers:
    def __init__(self, family: DecodeBuffer | None):
        self._set = limits_of_the_environment()
        self._family, self._kv_bytes = {}, None
        if family is not None:
            values = zip(LIMITS, (family.operations, family.elements), strict=True)
            self._family = {name: v for name, v in values if name not in self._set}
            self._kv_bytes = family.kv_bytes if self._family else None
        self._now = self._family

    @property
    def is_mlx(self) -> bool:
        """Whether no step ever gets other limits than MLX has."""
        return not self._family

    def __call__(self, kv_bytes: int) -> dict[str, int]:
        """MLX's configuration for a step over caches of this size."""
        fits = self._family and kv_bytes <= self._kv_bytes
        self._now = self._family if fits else {}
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
                told[name] = {"value": now[name], "source": "model family"}
            else:
                told[name] = {"value": None, "source": "mlx"}
        # Above it the family's limits do not hold.
        told["family_up_to_kv_bytes"] = self._kv_bytes
        return told

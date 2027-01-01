"""Server-side defaults for what a request may leave out.

Precedence, highest first: the request, a `beam serve` flag, the model's
``generation_config.json``, mlx-lm's own defaults. ``sources`` records
which of the four each value came from, for the start banner and /health.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, fields
from pathlib import Path

from mlx_beam.package import (
    GENERATION_CONFIG,
    generation_config_error,
    read_generation_config,
)

# mlx-lm's defaults (sample_utils.make_sampler, server.py at the pin).
MLX_LM_DEFAULTS = {
    "temperature": 0.0,
    "top_p": 1.0,
    "top_k": 0,
    "min_p": 0.0,
    "repetition_penalty": None,
    "presence_penalty": None,
    "frequency_penalty": None,
    "chat_template_args": {},
}

# Ours: no reasoning budget, no reserve, and room for reasoning before the answer, which
# mlx-lm's 512 tokens are not: a model of 3B reasons for 1,300 to 2,000 on a hard
# question (2027-01-01, M5 Ultra). 32768 is a placeholder for more than an answer takes:
# a model in a loop still ends, at 50 tokens per second after 11 minutes.
BEAM_DEFAULTS = {
    "max_completion_tokens": 32768,
    "max_reasoning_tokens": None,
    "min_response_tokens": 0,
    "compatibility_mode": "off",
}

# Logits can be float16, which ends at 65504: a logit of 600 fits divided by 0.01.
# At 0.001 log probabilities were NaN (2026-12-24, M5 Ultra, tiny random model).
MIN_REPETITION_PENALTY = 0.01

# What a request may ask for; a default outside this is refused at start,
# not on every request that leaves the field empty.
RANGES = {
    "temperature": (0.0, 2.0),
    "top_p": (0.0, 1.0),
    "min_p": (0.0, 1.0),
    "top_k": (-1, None),
    "repetition_penalty": (MIN_REPETITION_PENALTY, None),
    "presence_penalty": (-2.0, 2.0),
    "frequency_penalty": (-2.0, 2.0),
    "max_completion_tokens": (1, None),
    "max_reasoning_tokens": (0, None),
    "min_response_tokens": (0, None),
}

# The generation_config.json keys we read, and what they map to.
GENERATION_CONFIG_KEYS = {
    "temperature": "temperature",
    "top_p": "top_p",
    "top_k": "top_k",
    "min_p": "min_p",
    "repetition_penalty": "repetition_penalty",
    "presence_penalty": "presence_penalty",
    "frequency_penalty": "frequency_penalty",
}


def is_finite_number(value) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:  # an integer above every float
        return False


@dataclass
class RequestDefaults:
    max_completion_tokens: int = BEAM_DEFAULTS["max_completion_tokens"]
    temperature: float = 0.0
    top_p: float = 1.0
    top_k: int = 0
    min_p: float = 0.0
    repetition_penalty: float | None = None
    presence_penalty: float | None = None
    frequency_penalty: float | None = None
    # Handed to every chat template render; a request's chat_template_kwargs
    # override it key by key.
    chat_template_args: dict = field(default_factory=dict)
    # Reasoning tokens a request may spend when it names no budget (None:
    # unbounded) and the room the answer keeps after the think block.
    max_reasoning_tokens: int | None = None
    min_response_tokens: int = 0
    # What the server does with a wish that the model cannot fulfil.
    compatibility_mode: str = "off"
    sources: dict[str, str] = field(default_factory=dict)

    def __post_init__(self):
        # A bare instance carries the built-in numbers, so say so.
        for f in fields(self):
            if f.name != "sources":
                self.sources.setdefault(
                    f.name, "mlx-beam" if f.name in BEAM_DEFAULTS else "mlx-lm"
                )

    @classmethod
    def resolve(
        cls, model_path: str | Path | None = None, flags: dict | None = None
    ) -> RequestDefaults:
        """Flags beat the model's generation_config.json, which beats mlx-lm."""
        values = {
            k: (dict(v) if isinstance(v, dict) else v)
            for k, v in MLX_LM_DEFAULTS.items()
        }
        sources = {k: "mlx-lm" for k in values}
        values.update(BEAM_DEFAULTS)
        sources.update({k: "mlx-beam" for k in BEAM_DEFAULTS})
        cfg = read_generation_config(Path(model_path)) if model_path else {}
        for key, ours in GENERATION_CONFIG_KEYS.items():
            if key in cfg and cfg[key] is not None:
                values[ours] = cfg[key]
                sources[ours] = GENERATION_CONFIG
        if cfg.get("do_sample") is False:
            # Greedy by the model author's word; temperature 0 is greedy here.
            values["temperature"] = 0.0
            sources["temperature"] = GENERATION_CONFIG
        for key, value in (flags or {}).items():
            if value is not None:
                values[key] = value
                sources[key] = "flag"
        for key, (lo, hi) in RANGES.items():
            value = values.get(key)
            if value is None:
                continue
            # The request parser's rules (chat.py): a finite number in the
            # range - a default a request could not ask for would fail every
            # request that leaves the field.
            if (
                is_finite_number(value)
                and (lo is None or value >= lo)
                and (hi is None or value <= hi)
            ):
                continue
            allowed = f"a request may use {lo} to {hi if hi is not None else 'any'}"
            if sources[key] == GENERATION_CONFIG:
                file = Path(model_path) / GENERATION_CONFIG
                reason = f"{file}: {key} is {value!r}; {allowed}"
                raise generation_config_error(file, reason)
            raise ValueError(f"{key} from {sources[key]} is {value!r}; {allowed}")
        out = cls(**{k: values[k] for k in values})
        out.sources = sources
        return out

    def describe(self) -> dict:
        return {
            f.name: {"value": getattr(self, f.name), "source": self.sources.get(f.name)}
            for f in fields(self)
            if f.name != "sources"
        }

"""The entry point mlx-beam finds (group `mlx_beam.modalities`): serves a
checkpoint whose model type has a tower family here and whose config
carries a vision_config; a type the package knows and cannot serve is
claimed and refused with its reason, so the health says why."""

from __future__ import annotations

import logging
from pathlib import Path

# `contract` first: it says when mlx-beam is too old for the others.
from mlx_beam_vision import contract, families  # noqa: F401
from mlx_beam_vision.families import FAMILIES, UNSERVED
from mlx_beam_vision.frontend import (
    NativePrompt,
    VisionFrontend,
    load_image_processor,
    load_processor,
    mistral_common_backend,
    native_encoder,
)

logger = logging.getLogger("beam.vision")


def family_for(config: dict) -> str | None:
    if not config.get("vision_config"):
        return None
    return FAMILIES.get(config.get("model_type", ""))


def unserved(config: dict) -> str | None:
    """Why a checkpoint with a tower is not served, for a type that is
    known and not built; None for every other checkpoint."""
    if not config.get("vision_config"):
        return None
    return UNSERVED.get(config.get("model_type", ""))


def supports(config: dict) -> bool:
    return family_for(config) is not None or unserved(config) is not None


def needs(config: dict) -> tuple[str, ...]:
    """What the family's tower asks of the prefill, known before any
    weight is read - so a trunk that cannot serve it is refused first."""
    if unserved(config) is not None:
        # Nothing to ask of the trunk: the refusal is the stated reason.
        return ()
    family = family_for(config)
    if family is None:
        return ("input_embeddings",)
    return families.needs(family, config)


def files(model_path, config: dict) -> list[str]:
    """The files of the checkpoint that `load` will read the tower from."""
    family = family_for(config)
    return [] if family is None else families.files(family, Path(model_path))


def load(model, model_path, config: dict, tokenizer, *, trust_remote_code=False):
    kind = config.get("model_type")
    reason = unserved(config)
    if reason is not None:
        # Before any processor or tokenizer of the checkpoint is touched.
        raise ValueError(f"{kind}: {reason}")
    family = family_for(config)
    if family is None:
        raise ValueError(f"no tower family for model type {kind!r}")
    tower = families.module_for(family).Tower(config, Path(model_path))
    backend = mistral_common_backend(tokenizer)
    if backend is not None:
        return VisionFrontend(None, tower, family, renderer=backend)
    if native_encoder(tokenizer) is not None:
        # The engine renders the prompt: no processor, tokenizer or code of
        # the checkpoint is loaded, with remote code allowed or not.
        image_processor, info = load_image_processor(Path(model_path), tower)
        native = NativePrompt(tokenizer, image_processor, config)
        return VisionFrontend(None, tower, family, processor_info=info, native=native)
    processor, info = load_processor(Path(model_path), config, trust_remote_code)
    known = getattr(getattr(tokenizer, "client_text", None), "known", ())
    return VisionFrontend(processor, tower, family, processor_info=info, known=known)

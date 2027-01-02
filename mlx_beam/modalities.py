"""Modalities beyond text come from separate packages; the core knows them
only through the entry-point group `mlx_beam.modalities` and this contract.

A provider module exposes `supports(config) -> bool` (the checkpoint's
config.json, plus what it ships), `load(model, model_path, config,
tokenizer, *, trust_remote_code=False) -> Frontend`, and may expose
`needs(config) -> tuple[str, ...]` - what its frontend will ask of the
prefill - and `files(model_path, config) -> list[str]` - the files of
the checkpoint that `load` will read a tower from -, both known before
any weight is there; a file that is not named is not fetched. A frontend
turns a request's messages and images into the prompt's token ids
(`build`) and, once the request is known to fit, the images into the
spans the prefill embeds (`encode`), and says what it is (`describe`).
Nothing here imports a frontend: the core without the package answers
image input with a 400 that names the extra, never with a guess.
"""

from __future__ import annotations

import hashlib
import logging
import sys
from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass, field, replace
from functools import cached_property
from importlib.metadata import entry_points
from itertools import chain
from pathlib import Path
from typing import Any, Protocol

from mlx_beam import __version__
from mlx_beam.engine.arrays import materialize
from mlx_beam.engine.memory import LimitTooLow
from mlx_beam.engine.request import ImageSpan
from mlx_beam.families import edit_template
from mlx_beam.foreign_text import one_line

logger = logging.getLogger("beam.modalities")

# Why there is no frontend where no package is installed.
NOT_INSTALLED = (
    "the 'vision' extra (mlx-beam[vision]) is not installed, which serves "
    "checkpoints with a vision tower"
)

ENTRY_POINT_GROUP = "mlx_beam.modalities"


@dataclass(frozen=True)
class Image:
    """An image as the request carried it: the bytes and their digest, the
    prefix cache's key for the span it becomes."""

    data: bytes

    @cached_property
    def digest(self) -> str:
        # Hashed once: a span per placeholder run reads it, Mistral has dozens.
        return hashlib.sha256(self.data).hexdigest()


class UnreadableImages(ValueError):
    """Images that cannot be given to the model, whatever else the request holds:
    why, by digest. `in_results`: only where they stand in a tool result; the same
    image from the user is taken."""

    def __init__(self, reasons: dict[str, str], in_results: bool = False):
        super().__init__(next(iter(reasons.values())))
        self.reasons = reasons
        self.in_results = in_results


@dataclass
class Built:
    """A prompt with images. Its length is known before its tokens are written
    out, so one that does not fit is refused by its length alone."""

    # Text and images in turn, text first and last. A text is a list of token
    # ids, an image whatever has a length and gives its ids.
    pieces: list[Collection[int]]
    # In the order of their pieces.
    images: list[Image] = field(default_factory=list)
    # Where the assistant's own turn begins in the tokens; 0 when the frontend
    # cannot tell: the whole prompt is then searched for an open think block.
    assistant_start: int = 0
    # What the frontend keeps of each image for `Frontend.positions`.
    grids: list = field(default_factory=list)
    # Digests of the images that the user sent. None of them can be left out: the
    # first that cannot be decoded ends the work.
    by_user: frozenset[str] = frozenset()

    def __len__(self) -> int:
        return sum(len(piece) for piece in self.pieces)

    @property
    def image_tokens(self) -> int:
        """Those of the images, with their frames."""
        return sum(len(piece) for piece in self.pieces[1::2])

    @cached_property
    def tokens(self) -> list[int]:
        return list(chain.from_iterable(self.pieces))

    def text_from(self, start: int) -> list[int]:
        """The tokens from `start` on without those of the images."""
        text, at = [], 0
        for i, piece in enumerate(self.pieces):
            if i % 2 == 0:
                text += piece[max(0, start - at) :]
            at += len(piece)
        return text

    def with_text(self, tokens: list[int]) -> Built:
        """The prompt with more text at its end."""
        return replace(self, pieces=[*self.pieces[:-1], [*self.pieces[-1], *tokens]])


class Frontend(Protocol):
    name: str
    # What the prefill must take of the model for this frontend's spans:
    # "input_embeddings" always, "layer_hook" when a family adds per-layer
    # extras (DeepStack). A frontend without the attribute needs the first.
    needs: tuple[str, ...]
    # The chat template of the text path, which the server sets in place of the
    # processor's own: the checkpoint's, as edited, or that of a flag. None: the
    # tokenizer has none.
    chat_template: str | None

    def build(
        self,
        messages: list[dict],
        images: Sequence[Image],
        template_kwargs: dict,
        max_image_tokens: int | None = None,
    ) -> Built:
        """The prompt for `messages` (content lists with `{"type": "image"}`
        parts in the order of `images`), rendered by the model's own
        template and processor. An image takes the tokens it has at the size
        the processor gives it, read from its header: no pixel is decoded, so
        a request that does not fit costs no more than its text. Images that
        take more than `max_image_tokens` together raise `ContextTooLong`, and
        those behind the one that is too many are not looked at; None, for a
        model that names no context, is a bound of the frontend's. Images whose
        header or size is refused raise `UnreadableImages`, all in one, and so do
        those of tool results where the format takes none there. A request
        the template, the processor or the renderer refuses raises
        `ValueError` (or Jinja's `TemplateError`): the client's 400.
        Anything else is the server's 500."""

    def positions(self, built: Built) -> tuple[Any, int]:
        """For a text model that rotates with several position axes (Qwen's
        MRoPE): the positions of the prompt's tokens and the shift the decode
        continues with (GenerationRequest.positions, rope_delta). None and 0
        for a text model that reads one position per token."""

    def encode(
        self, built: Built, proceed: Callable[[], object] = lambda: None
    ) -> list[ImageSpan]:
        """The spans of a built prompt: its images decoded, prepared and
        encoded by the tower a few at a time, so the pixels in memory are
        bounded, however many there are. The features of an image do not depend
        on the others: a cache may have them from another request. `proceed` is
        called when the turn of an image has come, ahead of its decoding; what
        it raises ends the work and is passed on as it is. An image that cannot be
        decoded raises `UnreadableImages`: one of `by_user` at once, others in one
        when the rest is encoded. Else it raises as `build` does."""

    def describe(self) -> dict: ...


# Providers registered in-process (tests, embedding use); entry points
# come after them.
_registered: list[Any] = []


def register(provider: Any) -> None:
    _registered.append(provider)


def providers() -> tuple[list[Any], str | None]:
    """(the providers there are, why the last one that is installed and broken
    did not load)."""
    found, broken = list(_registered), None
    for ep in entry_points(group=ENTRY_POINT_GROUP):
        try:
            found.append(ep.load())
        except Exception as e:  # noqa: BLE001 - a broken package is reported, not fatal
            broken = f"modality provider {ep.name} failed to load: {e!r}"
            logger.warning("%s", broken)
    return found, broken


def unmet_needs(model, needs: Sequence[str]) -> list[str]:
    """What of `needs` the model's text trunk does not take - read from
    the model, not promised by the family."""
    from mlx_beam.engine.priming import image_capabilities

    can = image_capabilities(model)
    return [name for name in needs if not can.get(name, False)]


def image_files(model: Any | None, model_path: Path, config: dict) -> list[str]:
    """The files that `load_frontend` will read a tower from, asked before they are
    there; [] where nothing here serves this checkpoint. `model` needs no weights;
    None leaves out what the provider needs of it."""
    for provider in providers()[0]:
        try:
            if not provider.supports(config):
                continue
            stated = getattr(provider, "needs", None)
            if model is not None and stated and unmet_needs(model, stated(config)):
                continue
        except Exception:  # noqa: BLE001 - load_frontend meets it again and reports it
            continue
        name = getattr(provider, "__name__", str(provider))
        if not hasattr(provider, "files"):
            logger.warning(
                "modality provider %s is too old to name its files, and only those in "
                "the model's own are fetched; update the package",
                name,
            )
            return []
        try:
            return list(provider.files(model_path, config))
        except Exception as e:  # noqa: BLE001 - one provider's failure is its own
            said = one_line(f"{name}: {e!r}")  # It may quote the checkpoint.
            logger.warning("modality provider names no files: %s", said)
    return []


def _compare_templates(frontend, tokenizer) -> None:
    """Logs that the processor has another template than the one rendered."""
    own = getattr(getattr(frontend, "processor", None), "chat_template", None)
    if not isinstance(own, str):
        return
    edited, _ = edit_template(tokenizer.think_markers, own)
    if tokenizer.chat_template not in (own, edited):
        logger.warning(
            "the processor has another chat template than the server renders: "
            "requests with images use the server's, and are refused where that "
            "places no image"
        )


def _check_contract(frontend: Any) -> None:
    """RuntimeError for a frontend of a release before `encode`. pip leaves an
    installed package as it is when only the other one is updated, and each
    request with an image would then be a 500."""
    if callable(getattr(frontend, "encode", None)):
        return
    package = sys.modules.get(type(frontend).__module__.partition(".")[0])
    version = getattr(package, "__version__", "of an unknown version")
    raise RuntimeError(
        f"{frontend.name} {version} is too old for mlx-beam {__version__}; update "
        f"both: pip install -U mlx-beam {frontend.name}"
    )


def load_frontend(
    model,
    model_path,
    config: dict,
    tokenizer,
    *,
    trust_remote_code: bool = False,
    read: Callable[[list], None] | None = None,
) -> tuple[Frontend | None, str | None]:
    """(frontend, reason): the first provider that supports this checkpoint
    and whose needs the model's trunk meets, loaded; else None and why: a
    provider was refused or is broken, none supports the checkpoint, or none is
    installed. The health carries it, the core stays text-only. A provider that
    states its needs up front is refused before its tower is read. `read` evaluates
    the tower's weights; where they have no room, `LimitTooLow` leaves here."""
    from mlx_beam.engine.priming import mrope_layout

    found, reason = providers()
    for provider in found:
        name = getattr(provider, "__name__", str(provider))
        try:
            if not provider.supports(config):
                continue
            stated = getattr(provider, "needs", None)
            missing = unmet_needs(model, stated(config)) if stated else []
            if not missing:
                frontend = provider.load(
                    model,
                    model_path,
                    config,
                    tokenizer,
                    trust_remote_code=trust_remote_code,
                )
                _check_contract(frontend)
                # The tower computes in request threads; what the load left
                # lazy carries this thread's stream.
                n = materialize(frontend, read=read)
                logger.info("modality %s: %d arrays evaluated", name, n)
                missing = unmet_needs(
                    model, getattr(frontend, "needs", ("input_embeddings",))
                )
                name = frontend.name
                template = getattr(tokenizer, "chat_template", None)
                if isinstance(template, str):
                    # A turn is shaped for the template of the text path.
                    frontend.chat_template = template
                    _compare_templates(frontend, tokenizer)
        except LimitTooLow:
            raise
        except Exception as e:  # noqa: BLE001 - one provider's failure is its own
            reason = one_line(f"{name}: {e}")  # It may quote the checkpoint.
            logger.warning("modality provider %s", reason)
            continue
        if missing:
            reason = (
                f"{name} needs {', '.join(missing)} of the text model, "
                f"which {type(model).__name__} does not take"
            )
            if "position_ids" in missing and mrope_layout(model) is False:
                reason += (
                    " (its rope parameters name no interleaved MRoPE section, "
                    "so it rotates by one position per token)"
                )
            logger.warning("modality provider refused: %s", reason)
            continue
        logger.info("modality: %s", frontend.describe())
        return frontend, None
    if reason is None and found:
        reason = "no installed vision package serves this checkpoint"
    return None, reason or NOT_INSTALLED

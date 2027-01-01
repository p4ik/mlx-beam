"""What a caller hands the engine and what it gets back."""

from __future__ import annotations

import hashlib
import queue
import struct
import threading
import time
import uuid
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from functools import cached_property
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from mlx_beam.engine.thinking import ReasoningLimits


@dataclass
class SamplingParams:
    temperature: float = 0.0
    top_p: float = 1.0
    top_k: int = 0
    min_p: float = 0.0
    # Tokens min_p may never filter away.
    min_tokens_to_keep: int = 1
    xtc_probability: float = 0.0
    xtc_threshold: float = 0.1
    # Ids XTC leaves alone (eos and newline, so it cannot cut the answer short).
    xtc_special_tokens: tuple[int, ...] = ()
    repetition_penalty: float | None = None
    repetition_context_size: int = 20
    presence_penalty: float | None = None
    presence_context_size: int = 20
    frequency_penalty: float | None = None
    frequency_context_size: int = 20
    logit_bias: dict[int, float] | None = None
    # A seeded request samples with its own random key.
    seed: int | None = None


@dataclass(frozen=True)
class ImageSpan:
    """An image's place in the prompt: the placeholder positions
    [start, end) whose embeddings come from the image's features rather
    than the vocabulary, the features (end - start, hidden) the frontend
    computed, optional features added at the image positions ahead of
    certain text layers (DeepStack: {layer index: features}, applied
    before that layer runs), and the image's digest - the prefix cache
    keys on it, so the same placeholders with another image never meet.
    `block` says the image's tokens attend to each other both ways in the
    text model's sliding layers (Gemma 4 from the 12B on): the
    prefill then keeps the span in one call and hands the model the
    block ids."""

    start: int
    end: int
    features: Any
    digest: str
    deepstack: Any = field(default_factory=dict)
    block: bool = False

    @property
    def extras(self) -> dict:
        """The per-layer features as a mapping, whatever form they came in
        (a sequence means one per layer from the first)."""
        if isinstance(self.deepstack, dict):
            return self.deepstack
        return dict(enumerate(self.deepstack))

    def __post_init__(self):
        if self.end <= self.start:
            raise ValueError("an image span must cover at least one position")


@dataclass
class GenerationRequest:
    """Token ids in, tokens out. Text belongs to the API layer."""

    tokens: list[int]
    max_tokens: int = 256
    sampling: SamplingParams = field(default_factory=SamplingParams)
    # Token-id sequences that end the generation; the model's eos ids belong here.
    stop_sequences: Sequence[Sequence[int]] = ()
    # Prompt positions worth a recurrent-state checkpoint (system end, user
    # ends); the prompt end always gets one.
    boundaries: Sequence[int] = ()
    # Where the system block ends: other chats behind it start from there. The
    # store keeps that prefix as an entry of its own where it has a place for one
    # (`PrefixStore.system_cap`).
    system_end: int | None = None
    # How many of the most likely tokens each event reports (0: none).
    top_logprobs: int = 0
    # Room the answer keeps after the think block; the reasoning budget is
    # cut to leave it (0: none reserved).
    min_response_tokens: int = 0
    # A prompt cap this request asks for; only lower than the engine's.
    max_prompt_tokens: int | None = None
    # Think markers and the reasoning budget; None: no budget, no forcing.
    reasoning: ReasoningLimits | None = None
    # Images in the prompt, by position; the prefill takes their features
    # in place of the placeholder tokens' embeddings.
    spans: Sequence[ImageSpan] = ()
    # The prompt's positions for a text model that rotates with several
    # axes (Qwen's MRoPE): shape (3, len(tokens)), time, height and width
    # per token. None: every token at its index, as for text. With them
    # the tokens after the prompt continue from the largest position plus
    # one, which `rope_delta` (that minus the token count) shifts them by.
    positions: Any = None
    rope_delta: int = 0
    request_id: str = field(default_factory=lambda: f"req_{uuid.uuid4().hex[:16]}")
    # Where the next turn is expected to go back to, for an entry with room for
    # one checkpoint only. None: to the end of the prompt.
    resume_at: int | None = None
    # Where what opens the answer begins. Up to here the next prompt has this one; what
    # is behind it its template may write another way. 0: not known.
    answer_start: int = 0
    # The prompt asks something after a turn that ended with an answer, not in the
    # middle of a loop of tools, as a subagent with the same history does.
    follows_answer: bool = False
    # The prompt goes on in a loop of tools: `resume_at` is not behind a question.
    in_loop: bool = False

    def __post_init__(self):
        if not self.tokens:
            raise ValueError("prompt is empty")
        if self.max_tokens < 1:
            raise ValueError("max_tokens must be at least 1")
        if self.top_logprobs < 0:
            raise ValueError("top_logprobs must not be negative")
        if self.min_response_tokens < 0:
            raise ValueError("min_response_tokens must not be negative")
        if self.positions is not None:
            shape = tuple(getattr(self.positions, "shape", ()))
            if shape != (3, len(self.tokens)):
                raise ValueError(
                    f"positions must have shape (3, {len(self.tokens)}), got {shape}"
                )
        for span in self.spans:
            if span.end > len(self.tokens):
                raise ValueError("an image span reaches past the prompt")
            if span.end == len(self.tokens):
                # The last prompt token is fed by the first generation
                # step, which knows no image features: an image there
                # would be read as its placeholder's embedding.
                raise ValueError(
                    "an image cannot be the last prompt token; the frame "
                    "of the assistant's turn must follow it"
                )
            # A segment ending inside a block would be prefilled in two calls.
            if span.block and any(span.start < b < span.end for b in self.boundaries):
                raise ValueError(
                    "a prompt boundary falls inside an image block; the "
                    "block's tokens attend to each other and are prefilled "
                    "in one call"
                )

    @cached_property
    def cache_key(self) -> list[int]:
        """What the prefix store keys on: the tokens, with every image
        span's positions replaced by ids derived from the image's digest -
        the same length, so boundaries keep their positions, and never a
        vocabulary id, so text never matches an image. Every position is
        its own 31-bit hash of the whole digest and the position, so the
        span carries 31 bits of the image's identity per position - two
        images share a key only if every one of those hashes collides, not
        when one slice of the digest does. Every token rotated at other
        than its index - an image's grid, the text after it - is keyed on
        its positions as well (`keyed`). Computed once and held: admission
        and the store read the same list, so it is never changed."""
        key = list(self.tokens)
        for span in self.spans:
            digest = bytes.fromhex(span.digest) if span.digest else b""
            for i in range(span.start, span.end):
                salt = (i - span.start).to_bytes(4, "little")
                h = hashlib.blake2b(digest, digest_size=4, salt=salt).digest()
                key[i] = -1 - (int.from_bytes(h, "little") % (2**31))
        if self.positions is not None:
            for i, pos in enumerate(zip(*self.positions.tolist(), strict=True)):
                key[i] = keyed(key[i], i, pos)
        return key

    def continuation_key(self, token: int, index: int) -> int:
        """The key of a token this row generated at prompt index `index`
        (past its prompt), as the next turn's prompt will key it: rotated
        at `index + rope_delta` on every axis."""
        if self.positions is None:
            return token
        p = index + self.rope_delta
        return keyed(token, index, (p, p, p))


def continued(positions: Any, length: int, rope_delta: int) -> Any:
    """A prompt's positions (3, L) for `length` tokens, those the row generated
    included, each at its index plus `rope_delta` on every axis."""
    import mlx.core as mx

    known = positions.shape[1]
    if length <= known:
        return positions
    more = mx.arange(known, length, dtype=positions.dtype) + rope_delta
    more = mx.broadcast_to(more, (3, length - known)).astype(positions.dtype)
    return mx.concatenate([positions, more], axis=1)


def keyed(base: int, index: int, pos: tuple[int, int, int]) -> int:
    """A token's key at its positions: the id (or the image digest's
    hash in its place) when the token sits at its index on every axis, as
    text does; else a hash of both, so the same id rotated elsewhere -
    the text after an image, an image's own grid, positions a library
    caller set - has another key. One rule for the prompt, an image span
    and a generated continuation, or the store's key and the lookup's
    part ways. A fixed hash, not `hash()`: the key goes to disk with the
    entry and must read the same in every process and version."""
    if pos == (index, index, index):
        return base
    packed = struct.pack("<qqqq", base, *pos)
    h = hashlib.blake2b(packed, digest_size=4).digest()
    return -1 - (int.from_bytes(h, "little") % (2**31))


@dataclass(frozen=True)
class TokenEvent:
    token: int
    logprob: float
    # "stop", "length", or None while the sequence keeps going.
    finish_reason: str | None = None
    # (token id, logprob) pairs, best first; only when the request asked.
    top_logprobs: tuple[tuple[int, float], ...] | None = None
    # On the last event: the think block was closed by force or cut by the
    # length limit; the answer after it was cut by the length limit.
    thinking_truncated: bool = False
    response_truncated: bool = False
    # The budget put this token there, not the model: part of a forced
    # close, the head of the answer included.
    forced: bool = False
    # The budget closed this block at once (opener, head and close): its
    # tokens count nothing, and with routing on none of their text is
    # shown. For a family whose head decides the flag starts at the head's end.
    suppressed: bool = False
    # What the budget booked as reasoning at this token: one inside a
    # block, the whole head at a label's end, nothing for a suppressed
    # block or outside one. usage.reasoning_tokens is the sum over the stream.
    reasoning_counted: int = 0


@dataclass(frozen=True)
class PromptProgress:
    processed: int
    total: int
    # Tokens the prompt cache already covered; not counted in ``processed``.
    cached: int


class ResultStream:
    """Per-request queue the worker fills; iterate to consume token events.

    Ends with ``finish_reason`` set on the last event. An exception put by the
    worker is raised to the consumer. ``cancel()`` asks the engine to drop the
    request; whatever was queued already stays readable.
    """

    def __init__(self, request: GenerationRequest, on_cancel):
        self.request = request
        self._queue: queue.Queue = queue.Queue()
        self._on_cancel = on_cancel
        self._cancelled = threading.Event()
        self.prompt_cached = 0
        # What the engine admitted: generated tokens, reasoning tokens within.
        self.completion_cap = request.max_tokens
        self.reasoning_cap: int | None = None
        # How often it started again to leave its memory to others.
        self.restarts = 0
        # Who gives way for want of memory is the one that came last.
        self.arrived = time.monotonic()
        # The tokens it had when it last came back from a pause.
        self.back_at: int | None = None
        self._done = False

    def put(self, item) -> None:
        self._queue.put(item)

    def cancel(self) -> None:
        if not self._cancelled.is_set():
            self._cancelled.set()
            self._on_cancel(self.request.request_id)

    @property
    def cancelled(self) -> bool:
        return self._cancelled.is_set()

    @property
    def ready(self) -> bool:
        """Something is queued: a consumer need not block for the next item."""
        return not self._queue.empty()

    def next_event(self, timeout: float | None = None) -> TokenEvent | None:
        """The next token event; None once the stream has ended. Raises
        ``queue.Empty`` when ``timeout`` passes without one (progress updates
        are passed over)."""
        if self._done:
            # Ended already: a finishing token leaves no sentinel behind, so
            # a further read would wait on an empty queue for ever.
            return None
        deadline = None if timeout is None else time.monotonic() + timeout
        while True:
            remaining = (
                None if deadline is None else max(0.0, deadline - time.monotonic())
            )
            item = self._queue.get(timeout=remaining)
            if item is None:
                self._done = True
                return None
            if isinstance(item, PromptProgress):
                continue
            if isinstance(item, BaseException):
                self._done = True
                raise item
            if item.finish_reason is not None:
                self._done = True
            return item

    def __iter__(self) -> Iterator[TokenEvent]:
        while not self._done:
            item = self.next_event()
            if item is None:
                return
            yield item

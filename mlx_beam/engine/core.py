"""The engine: one worker thread owns the model and runs the batch generator.

Callers submit token requests from any thread and read token events from a
per-request stream. Nothing here knows about text, HTTP or chat formats.
"""

from __future__ import annotations

import collections
import copy
import logging
import queue
import secrets
import sys
import threading
import time
import traceback
from dataclasses import asdict, replace
from datetime import UTC, datetime
from functools import partial
from itertools import pairwise
from typing import Any, Literal

import mlx.core as mx
import mlx.nn as nn

from mlx_beam._vendor.mlx_lm.generate import (
    LAYER_TAKES,
    BatchGenerator,
    GenerationBatch,
    PromptStart,
    StopSequences,
    _merge_caches,
)
from mlx_beam._vendor.mlx_lm.sample_utils import make_logits_processors
from mlx_beam.choice import Choice
from mlx_beam.engine import exact, persist
from mlx_beam.engine.arrays import materialize
from mlx_beam.engine.decode_buffer import MLX, DecodeBuffers
from mlx_beam.engine.kv import (
    KVPolicy,
    describe_caches,
    for_prefill,
    for_store,
    keeps_codes,
    kept_notice,
    kv_exceptions,
    leaves,
    make_request_cache,
)
from mlx_beam.engine.layout import text_model
from mlx_beam.engine.memory import LimitTooLow, MemoryLimit
from mlx_beam.engine.pace import SMALLEST, PrefillPace
from mlx_beam.engine.pause import Paused, shapes
from mlx_beam.engine.prefix import (
    HEAD,
    Entry,
    Hit,
    Origin,
    PrefixStore,
    Turn,
    earliest,
    next_start,
    recurrent_layers,
    snapshot_window,
    window_layers,
)
from mlx_beam.engine.priming import (
    PrimingPromptBatch,
    image_capabilities,
    mrope_layout,
    positions_before,
    rotates_by_positions,
)
from mlx_beam.engine.proposer import check_head, trunk
from mlx_beam.engine.regulator import PLAIN_STEPS
from mlx_beam.engine.request import (
    GenerationRequest,
    PromptProgress,
    ResultStream,
    SamplingParams,
    TokenEvent,
    continued,
)
from mlx_beam.engine.sampling import SamplerPool, SeededSampler, is_greedy, top_logprobs
from mlx_beam.engine.speculative import (
    SpeculativeGenerationBatch,
    Speculator,
    rollback_check,
    width_check,
)
from mlx_beam.engine.thinking import (
    ContextTooLong,
    ThinkingBudget,
    budget,
    close_cost,
    close_counted,
    head_end,
    most_close_cost,
    opens_block,
    outside_budget,
    refuse_above,
)
from mlx_beam.engine.valve import MIN_WIDTH, PEAK, PrefillValve

logger = logging.getLogger(__name__)

# A prefill the valve stalls: rounds with the store empty and nothing
# decoding before a prompt starts again or is refused, and the pause between
# two of them while something else may free memory (placeholder).
STALL_ROUNDS = 3
STALL_SLEEP_S = 0.05
# The caches of a paused answer go to disk where so many times their size is free
# (placeholder).
DISK_MARGIN = 1.1
# All answers stand still while one that pauses waits for the lock of that folder. Who
# has it lists the files and removes some: ms (placeholder).
PAUSE_LOCK_WAIT_S = 0.5

# What the log says when beam starts to do more about the memory limit.
STAGE_NOTES = {
    "frees": "entries of the prompt cache go",
    "waits": "new prompts wait",
    "pauses": "answers pause",
}
# An answer that paused comes back when each row, itself included, has room for so
# many more tokens. 0, 512 and 2048 gave 10, 9 and 9 pauses at about the same speed
# (2026-12-25, M5 Ultra).
RESERVE_TOKENS = 512

# An image row of a trunk that reads positions ahead of a call (Qwen4's key
# blocks) takes drafts from no proposer until a verify cycle over it is proven.
IMAGE_ROWS_PLAIN = "speculative decoding of an image row of this model is not proven"


class EngineDead(RuntimeError):
    """The worker thread has ended; the engine answers nothing any more."""


class InvalidRequest(ValueError):
    """A request the worker would choke on; refused before it is queued."""


class QueueFull(RuntimeError):
    """More requests are waiting than --max-queued allows; try again later."""


def _model_args(model: Any) -> list:
    """Where a model keeps its sizes: the args its text model is built from,
    its own, which some classes call `config`, and the `text_config` dict a
    multimodal wrapper stores beside them (gemma3n)."""
    args = getattr(model, "args", None)
    if args is None:
        args = getattr(model, "config", None)
    # The text model's first: a wrapper's own size can be the class's default.
    found = [text_model(model).args, args, getattr(args, "text_config", None)]
    return [sizes for sizes in found if sizes is not None]


def _model_int(model: Any, names: tuple[str, ...]) -> int | None:
    for args in _model_args(model):
        for name in names:
            value = (
                args.get(name) if isinstance(args, dict) else getattr(args, name, None)
            )
            if isinstance(value, int) and not isinstance(value, bool) and value > 0:
                return value
    return None


def model_vocab_size(model: Any) -> int | None:
    """What the args say, else the rows of the token embedding; None where the
    model has tables of several lengths and does not say which is the tokens'."""
    named = _model_int(model, ("vocab_size", "num_vocab"))
    if named is not None:
        return named
    tables = nn.Embedding, nn.QuantizedEmbedding
    rows = {m.weight.shape[0] for m in model.modules() if isinstance(m, tables)}
    return rows.pop() if len(rows) == 1 else None


def model_context_length(model: Any) -> int | None:
    names = "max_position_embeddings", "max_seq_len", "n_positions"
    return _model_int(model, (*names, "model_max_length", "block_size"))


def _logits_processors(p: SamplingParams):
    return make_logits_processors(
        logit_bias=p.logit_bias,
        repetition_penalty=p.repetition_penalty,
        repetition_context_size=p.repetition_context_size,
        presence_penalty=p.presence_penalty,
        presence_context_size=p.presence_context_size,
        frequency_penalty=p.frequency_penalty,
        frequency_context_size=p.frequency_context_size,
    )


def _force_zero(tokens: mx.array, logits: mx.array) -> mx.array:
    """The warm-up's lookup rows write zeros, whatever the weights."""
    return mx.where(mx.arange(logits.shape[-1]) == 0, logits, -mx.inf)


def memory_snapshot() -> dict:
    """Metal allocator counters in bytes. `ps` RSS does not see these buffers,
    so the transient of an exact prefill only shows up here; `peak` holds
    since start or the last `reset_peak_memory`."""
    return {
        "active": int(mx.get_active_memory()),
        "peak": PEAK.highest(),
        "cache": int(mx.get_cache_memory()),
    }


def reset_peak_memory() -> dict:
    """Start a fresh peak window; returns the counters as they were. mlx
    zeroes the peak rather than seeding it with `active`, so the window's
    peak is what the next allocations reach."""
    before = memory_snapshot()
    PEAK.reset()
    return before


# The rows that decode together and the prompts that prefill together, unless
# they are set (mlx-lm's server has 32 and 8; placeholders).
DECODE_CONCURRENCY = 8
PROMPT_CONCURRENCY = 2
# The most tokens of a prefill call where its size is set, unless the slice is
# larger; sized by its time (`--prefill-slice auto`), it has no such default.
PREFILL_STEP_SIZE = 2048
PREFILL_SLICE = 512


# A step that requests share rounds in another way than one of a request alone.
ONE_AT_A_TIME = "--exact-verify on runs one request at a time"


def batch_rows(
    decode: int | None, prompt: int | None, is_exact: bool = False
) -> tuple[int, int]:
    """The decode and the prompt concurrency: a value that was set holds, and
    the default beside it gives way; `is_exact` makes that one request. `ValueError`
    when both are set and more prompts would prefill than rows decode, when a value is
    below 1, or above it beside `is_exact`."""
    if min(1 if decode is None else decode, 1 if prompt is None else prompt) < 1:
        raise ValueError("the decode and the prompt concurrency must be at least 1")
    if is_exact:
        for name, rows in (("decode", decode), ("prompt", prompt)):
            if rows is not None and rows > 1:
                raise ValueError(
                    f"{ONE_AT_A_TIME}, and --{name}-concurrency {rows} asks for more: "
                    "leave it out, or take --exact-verify auto"
                )
        return 1, 1
    if prompt is None:
        decode = DECODE_CONCURRENCY if decode is None else decode
        return decode, min(PROMPT_CONCURRENCY, decode)
    if decode is None:
        return max(DECODE_CONCURRENCY, prompt), prompt
    if prompt > decode:
        raise ValueError(
            f"--prompt-concurrency {prompt} is more than --decode-concurrency "
            f"{decode}: a prompt is read only with a row to decode in; raise "
            "--decode-concurrency or leave --prompt-concurrency unset"
        )
    return decode, prompt


def why_so_many(decode: int, is_told: bool, is_exact: bool) -> str:
    """Where a decode concurrency of `batch_rows` comes from, for the log and /health.
    `is_exact` is named also beside a flag: without drafts nothing else tells it."""
    if is_exact:
        return ONE_AT_A_TIME
    if is_told:
        return "flag"
    return "default" if decode == DECODE_CONCURRENCY else "as --prompt-concurrency"


class Engine:
    def __init__(
        self,
        model: Any,
        *,
        model_key: str = "model",
        kv_policy: KVPolicy | None = None,
        decode_concurrency: int | None = None,
        prompt_concurrency: int | None = None,
        prefill_step_size: int | None = None,
        prefill_slice: int | Literal["auto"] = PREFILL_SLICE,
        decode_share: float = 0.5,
        decode_buffer: Choice = MLX,
        prompt_cache_size: int = 16,
        prompt_cache_bytes: int | None = None,
        checkpoint_stride: int = 2048,
        checkpoint_stride_max: int = 4,
        max_context: int | None = None,
        max_prompt_tokens: int | None = None,
        max_queued: int | None = None,
        proposer: Any = None,
        max_draft_tokens: int = 3,
        exact_verify: str = "off",
        prompt_cache_dir: str | None = None,
        prompt_cache_save_seconds: float = 8.0,
        prompt_cache_disk_bytes: int = 100 * 1024**3,
        cache_identity: dict | None = None,
        streamed: dict[str, Any] | None = None,
        ngram_table: Choice | None = None,
        memory_limit: MemoryLimit | None = None,
    ):
        self.model = model
        self.model_key = model_key
        # Parts of the model read from the checkpoint's files as it runs, by
        # name: each reports itself to /health and is closed with the worker.
        self.streamed = dict(streamed or {})
        # Where the n-gram table of the model lies; None: it has none.
        self.ngram_table = ngram_table
        # The one that reads for a prefill call before it runs and for a decode step
        # while it does.
        self._ahead = next(
            (part for part in self.streamed.values() if hasattr(part, "prefill")), None
        )
        self.kv_policy = kv_policy or KVPolicy()
        # Speculative decoding: a proposer drafts, the verify cycle in
        # SpeculativeGenerationBatch checks.
        # uid -> None for a greedy row, its SeededSampler for a sampled one:
        # the verify draws through it and the proposer drafts through it. A
        # row present here may draft in a cycle; its thinking budget, if
        # any, is checked per cycle.
        self._spec_coupling: dict[int, SeededSampler | None] = {}
        # uid -> the request's image spans, read by the prefill.
        self._spans: dict[int, tuple] = {}
        # The prompt's multimodal positions and rope delta per live row
        # (GenerationRequest.positions); text rows have no entry.
        self._positions: dict[int, tuple] = {}
        # What the trunk takes of an image request; checked at submit so a
        # frontend the model cannot serve is a 400, not a dead worker.
        self.image_capabilities = image_capabilities(model)
        self._positions_before = positions_before(model)
        # Image rows exist only where the trunk has the layout to rotate them.
        takes = self.image_capabilities["position_ids"]
        self._image_rows = takes and rotates_by_positions(model)
        self.speculator: Speculator | None = None
        # The projections this start swapped for the exact kernels, the ones
        # it gives back at the end; set by the worker under `kernels`.
        self._exact_swapped: list | None = None
        if exact_verify not in ("auto", "on", "off", "positions"):
            raise ValueError(
                f"exact_verify must be auto, on, off or positions, got {exact_verify!r}"
            )
        is_exact = exact_verify == "on"
        # Whether a stored state may come from the fast verify of an earlier run.
        self._takes_fast_states = exact_verify in ("auto", "off")
        if proposer is not None:
            if max_draft_tokens < 1:
                raise ValueError("max_draft_tokens must be at least 1")
            # Default 3: estimated best for one row on a 27B (2.1x; 2026-09-19, M4 Pro);
            # a later one puts 4 ahead (2.60x against 2.46x; 2026-12-06, M4 Pro 64 GB).
            # The proposer keeps its own depth: a lookup's copies run past it.
            self.speculator = Speculator(
                proposer,
                max_draft_tokens,
                self._may_speculate,
                self._spec_coupling.get,
                self._ends_run,
            )
            # "auto" and "off": the block verify, whose width check /health
            # reports; "on": the block through the exact kernels; "positions":
            # the reference mode, one forward per token (plain decoding's cost,
            # exact by construction).
            self.speculator.exact_verify = exact_verify
            self.speculator.mode = {"on": "kernels", "positions": "positions"}.get(
                exact_verify, "block"
            )
        is_by_time = prefill_slice == "auto"
        if prefill_step_size is None and not is_by_time:
            prefill_step_size = max(PREFILL_STEP_SIZE, prefill_slice)
        # Proposes the width of a call; None: the slice is the width.
        self.prefill_pace = PrefillPace(prefill_step_size) if is_by_time else None
        self.kernels = self._fused_blocks()

        def outside() -> int:
            # Before the first call of a prompt its rows are not in it: 4 KiB a token,
            # 2 MiB for 512 (Qwen4-35B 4bit, 2026-12-25, reckoned).
            return 0 if self._ahead is None else self._ahead.ahead_bytes

        # What the process may hold in all; None: no limit but that of the device.
        self.memory_limit = memory_limit
        limited = {}
        if memory_limit is not None:
            limited = {
                # It counts what is outside of MLX already.
                "limit": lambda: memory_limit.for_prompts() + outside(),
                "make_way": memory_limit.make_way,
                "relieve": partial(self._evict_one, entries_only=True),
                "is_last": lambda: memory_limit.is_last,
                "small": SMALLEST,
                "peak": PEAK.of_call_alone,
            }
        # The prefill valve: the next call's peak estimated from the calls before,
        # held under min(recommended working set, held + pool + free, that limit).
        limits = [n for n in (prefill_slice, prefill_step_size) if isinstance(n, int)]
        self.prefill_valve = PrefillValve(
            narrowest=min([MIN_WIDTH, *limits]), outside=outside, **limited
        )
        if proposer is not None and memory_limit is not None:
            # What plain steps leave for the draft head goes into it in one call, beside a
            # step: 65 MiB for 512 tokens (Qwen4 35B, 2027-01-02, M5 Ultra).
            head = getattr(proposer, "second", proposer)
            head.pending_cap = self.prefill_valve.narrowest
        # The answers whose memory the prompts wait for that were held back.
        self._held_for: set[int] = set()
        # The answers that paused, the one that waits longest first, and by uid those
        # that came back and do not decode yet.
        self._paused: collections.deque[Paused] = collections.deque()
        self._returned: dict[int, Paused] = {}
        # Why answers that paused were read again, each said once in the log.
        self._read_again_for: set[str] = set()
        # Prompts refused because the stall could not end (health).
        self.stalls_refused = 0
        # Recurrent-state checkpoints inside a long prefill, every ``stride``
        # tokens and at most ``max`` per request, so an edit or a cancel
        # deep in a turn does not throw the whole turn away.
        self.checkpoint_stride = checkpoint_stride
        # The pruning keeps the newest and the oldest stride checkpoint and
        # drops from between them, so fewer than two cannot be honoured.
        self.checkpoint_stride_max = max(2, checkpoint_stride_max)
        # Prompt plus generation must fit; None reads the model's own limit.
        native = model_context_length(model)
        if max_context and native and max_context > native:
            # The model was not trained past its own window; a larger cap
            # would let a prompt run into positions it never saw.
            logger.warning(
                "max_context %d is above the model's %d; using the model's",
                max_context,
                native,
            )
            max_context = native
        self.max_context = max_context or native
        # A prompt above this is refused; a request may only lower it.
        self.max_prompt_tokens = max_prompt_tokens
        # Waiting requests beyond this are refused at once instead of queued.
        self.max_queued = max_queued
        self._rejected_queue_full = 0
        self.vocab_size = model_vocab_size(model)
        if self.vocab_size is None:
            logger.warning(
                "%s names no vocabulary size: a request with token ids or logit_bias "
                "is refused, and unless it is greedy also one with top_k, XTC, or "
                "min_tokens_to_keep beside min_p",
                type(model).__module__,
            )
        self._dead = False
        is_told = decode_concurrency is not None
        decode_concurrency, prompt_concurrency = batch_rows(
            decode_concurrency, prompt_concurrency, is_exact
        )
        source = why_so_many(decode_concurrency, is_told, is_exact)
        # Our names on the outside (mlx-lm's server flags), the generator's
        # keyword names on the inside.
        self.batching = dict(
            decode_concurrency=decode_concurrency,
            decode_concurrency_source=source,
            prompt_concurrency=prompt_concurrency,
            prefill_step_size=prefill_step_size,
            prefill_slice=prefill_slice,
            decode_share=decode_share,
        )
        self.decode_buffers = DecodeBuffers(decode_buffer)
        self._gen_args = dict(
            completion_batch_size=decode_concurrency,
            prefill_batch_size=prompt_concurrency,
            prefill_step_size=prefill_step_size or sys.maxsize,
            prefill_slice=PREFILL_SLICE if is_by_time else prefill_slice,
            prefill_pace=self.prefill_pace,
            decode_share=decode_share,
            # In decode steps only: one buffer of a wide prefill call could run
            # into the driver's timeout.
            decode_config=(None if self.decode_buffers.is_mlx else self.decode_buffers),
        )
        self.prefix_store = PrefixStore(
            max_entries=prompt_cache_size,
            max_bytes=prompt_cache_bytes if prompt_cache_bytes else 1 << 63,
        )
        self.prefix_store.queue = self._queue
        self.prefix_store.has_room_for = self._has_room_for
        # The store on disk: None without a directory. The identity names
        # the model files, the mlx and mlx-beam versions, the vision
        # frontend and the draft head; the worker derives the namespace.
        self.prompt_cache_dir = prompt_cache_dir
        # Default 8 s: placeholder, a launcher's 20 s stop less a running
        # prefill call and the process end; the lab run measures save_ms.
        self.prompt_cache_save_seconds = prompt_cache_save_seconds
        # Default 100 GB: the SSD tier's design figure, placeholder until a
        # lab run sizes a store on disk.
        self.prompt_cache_disk_bytes = prompt_cache_disk_bytes
        self.cache_identity = cache_identity
        if prompt_cache_dir is not None:
            if cache_identity is None:
                raise ValueError("prompt_cache_dir needs a cache_identity")
            need = ("model", "mlx", "engine", "mlx_lm")
            missing = [k for k in need if k not in cache_identity]
            if missing:
                raise ValueError(f"cache_identity lacks {', '.join(missing)}")
        self._persist: dict | None = (
            None if prompt_cache_dir is None else self._persist_zero()
        )
        # Set once the worker has read the folder: a stop before that must
        # not write an empty store over it.
        self._persist_loaded = False
        self._namespace: str | None = None
        self._namespace_parts: dict | None = None
        self._inbox: queue.Queue = queue.Queue()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._error: BaseException | None = None
        self._lock = threading.Lock()
        # Wakes an idle worker for a request in the inbox.
        self._arrived = threading.Condition(self._lock)
        self._cancelled: set = set()
        self._live: dict[int, ResultStream] = {}
        # uid -> (tokens already covered, checkpoints collected so far, the entry
        # that it started from)
        self._bookkeeping: dict[int, tuple[int, dict, Origin | None]] = {}
        # uid -> positions of the stride checkpoints (boundaries are never thinned)
        self._stride: dict[int, list[int]] = {}
        self._samplers = SamplerPool()
        self._budgets: dict[int, ThinkingBudget] = {}
        # What each budget said about a token, in order, from the step that
        # produced it (_on_step); the delivery loop takes them off the front.
        self._observed: dict[int, collections.deque] = {}
        # Out of the inbox and not in `_live` yet.
        self._admitting: ResultStream | None = None
        self._gen: BatchGenerator | None = None
        # What the generator had counted when the worker ended.
        self._counted = self._count(None)
        self._last_step = 0.0
        self._applied_caches: list[dict] | None = None
        # Of layers that the KV policy names and that keep full precision.
        self._kv_notice: str | None = None
        # Finished rows whose store entry could not be written (health).
        self.store_failures = 0
        # Checkpoints of running rows that went for a prompt without room (health).
        self.checkpoints_given_up = 0
        self._kv_exceptions = kv_exceptions(model)
        self._kv_quantizable = len(make_request_cache(model, KVPolicy())) - len(
            self._kv_exceptions
        )
        self._started_at = 0.0
        self._ready = threading.Event()
        # Four tokens: three through the prefill (the prompt batch, the KV
        # policy's write path) and the last through a decode step - a
        # single token skips the prefill entirely and a defect there would
        # surface on the first client request instead of here.
        self.warmup_tokens: list[int] = [0, 0, 0, 0]

    # -- lifecycle --------------------------------------------------------

    def _fused_blocks(self) -> dict[str, dict | None]:
        """Which blocks run in fused kernels of ours, by kind: those of the model and
        of the head that drafts for it."""
        proposer = None if self.speculator is None else self.speculator.proposer
        head = getattr(proposer, "head", None)
        parts = [self.model] if head is None else [self.model, head]
        return exact.fused_blocks(parts)

    def start(self, timeout: float | None = 600.0) -> Engine:
        """Start the worker and wait for its warm-up: a short prompt through
        the prefill and one decode step with the configured KV layout. A
        policy the model cannot carry fails here, not on the first client
        request. A second call while the first warm-up runs waits for it.
        Past `timeout`, counted from the first call, it raises EngineDead,
        and the worker ends at the end of its warm-up for every caller."""
        with self._lock:
            if self._thread is None:
                # Lazy arrays carry the loading thread's stream, which the
                # worker cannot use.
                if self.speculator is None:
                    n = materialize(self.model)
                else:
                    n = materialize(self.model, self.speculator.proposer)
                logger.info("%d arrays evaluated before the worker starts", n)
                # The proposer may have changed since the engine was made.
                self.kernels = self._fused_blocks()
                for kind, found in self.kernels.items():
                    if found is not None:
                        logger.info("kernels, %s: %s", kind, found)
                self._started_at = time.monotonic()
                self._thread = threading.Thread(
                    target=self._run, name="beam-engine", daemon=True
                )
                self._thread.start()
        return self._await_ready(timeout)

    def _await_ready(self, timeout: float | None) -> Engine:
        while not self._ready.wait(0.05):
            if not self._thread.is_alive():
                raise EngineDead(self._death_message())
            if timeout is not None and time.monotonic() - self._started_at > timeout:
                with self._lock:
                    if self._ready.is_set():
                        return self
                    # The worker ends at the warm-up's end instead of serving.
                    self._stop.set()
                raise EngineDead("engine warm-up did not finish in time")
        return self

    def stop(self, timeout: float | None = None) -> None:
        """Ask the worker to end and wait for it: the join covers a running
        generator step plus, with a store on disk, the save budget."""
        if timeout is None:
            timeout = 10.0 + (
                self.prompt_cache_save_seconds if self._persist is not None else 0.0
            )
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout)

    def __enter__(self) -> Engine:
        return self.start()

    def __exit__(self, *exc) -> None:
        self.stop()

    @property
    def alive(self) -> bool:
        return (
            self._thread is not None and self._thread.is_alive() and self._error is None
        )

    @property
    def last_step(self) -> float:
        """Monotonic time of the worker's last step: progress, not liveness."""
        return self._last_step

    # -- submission -------------------------------------------------------

    def submit(self, request: GenerationRequest) -> ResultStream:
        self._validate(request)
        for span in request.spans:
            # Materialised here, on the caller's stream: a graph left lazy
            # would be evaluated on the worker's stream, which cannot see it.
            mx.eval(span.features, *span.extras.values())
        stream = ResultStream(request, self._request_cancel)
        stream.completion_cap, stream.reasoning_cap = self.admit(request)
        with self._lock:
            self._refuse_without_place()
            self._inbox.put(stream)
            self._arrived.notify()
        return stream

    def check(self, request: GenerationRequest) -> None:
        """Raises what `submit` would refuse the request for by now, for a caller
        with work to do before it submits."""
        self._validate(request)
        self.admit(request)
        self.check_place()

    def check_place(self) -> None:
        """The part of `check` that changes while a caller works."""
        with self._lock:
            self._refuse_without_place()

    def _refuse_without_place(self) -> None:
        # The worker drains the inbox when it dies; a stream queued after
        # that would never be answered.
        if self._dead or not self.alive:
            raise EngineDead(self._death_message())
        waiting = self.waiting
        would_wait = self._open >= self.batching["decode_concurrency"]
        if self.max_queued is not None and would_wait and waiting >= self.max_queued:
            self._rejected_queue_full += 1
            raise QueueFull(
                f"{waiting} requests are waiting, the limit is {self.max_queued}"
            )

    @property
    def _open(self) -> int:
        """Requests the engine has to answer, the one on its way from the inbox
        to `_live` among them; read under the lock."""
        coming = self._admitting is not None
        return len(self._live) + coming + self._inbox.qsize()

    @property
    def waiting(self) -> int:
        """Requests beyond what the batch decodes at once: they wait for a
        slot, in our inbox or in the generator's backlog. `max_queued` is
        their limit."""
        return max(0, self._open - self.batching["decode_concurrency"])

    def _running_and_waiting(self) -> tuple[int, int]:
        """The open requests, each once: those being prefilled or decoded, and
        those that wait: a prompt for a slot, behind other prompts or parked at an
        image block, an answer that paused."""
        gen = self._gen
        with self._lock:
            if gen is None:
                return 0, self._open
            # A row that is not in `_live` yet counts as on its way.
            waiting = [seq[0] for seq in list(gen._unprocessed_sequences)]
            waiting += [batch.uids[0] for batch in list(gen._parked)]
            waiting += [paused.uid for paused in list(self._paused)]
            running = len(self._live) - sum(uid in self._live for uid in waiting)
            return running, self._open - running

    def admit(self, request: GenerationRequest) -> tuple[int, int | None]:
        """(tokens this request may generate, reasoning tokens within that)
        under the context and prompt caps; raises when it cannot fit."""
        prompt = len(request.tokens)
        cap = self.max_prompt_tokens
        if request.max_prompt_tokens is not None:
            if cap is not None and request.max_prompt_tokens > cap:
                raise InvalidRequest(
                    f"max_prompt_tokens ({request.max_prompt_tokens}) is above "
                    f"the server's {cap}; a request may only lower it"
                )
            cap = request.max_prompt_tokens
        refuse_above(cap, prompt)
        completion_cap, reasoning_cap = budget(
            self.max_context, prompt, request.max_tokens, request.min_response_tokens
        )
        limits = request.reasoning
        if limits is not None and reasoning_cap is not None:
            reasoning_cap = max(0, reasoning_cap - outside_budget(limits))
        if limits is not None and limits.max_tokens is not None:
            reasoning_cap = (
                limits.max_tokens
                if reasoning_cap is None
                else min(limits.max_tokens, reasoning_cap)
            )
        if (
            limits is not None
            and opens_block(limits)
            and reasoning_cap is not None
            and reasoning_cap <= head_end(limits) + close_counted(limits)
        ):
            # The block is open already: closing it costs the close and a
            # head's end whatever the cap says, and the reserve cannot be kept.
            reserve = request.min_response_tokens
            closing = most_close_cost(limits) if reserve else close_cost(limits)
            if completion_cap - closing < reserve:
                raise ContextTooLong(
                    f"the prompt opens a think block; closing it takes "
                    f"{closing} of the {completion_cap} completion tokens, "
                    f"below the {reserve} the answer reserves"
                )
        return completion_cap, reasoning_cap

    def _validate(self, request: GenerationRequest) -> None:
        if request.spans:
            can = self.image_capabilities
            if not can["input_embeddings"]:
                raise InvalidRequest(
                    "this model takes no input embeddings; it cannot serve images"
                )
            if not can["layer_hook"] and any(s.extras for s in request.spans):
                raise InvalidRequest(
                    "this model has no layer hook; the frontend's per-layer "
                    "image features cannot be applied"
                )
            if not can["block_mask"] and any(s.block for s in request.spans):
                raise InvalidRequest(
                    "this model takes no block ids; the image's tokens cannot "
                    "attend to each other"
                )
        if (
            request.positions is not None
            and not self.image_capabilities["position_ids"]
        ):
            why = (
                "this model's rope parameters name no interleaved MRoPE section"
                if mrope_layout(self.model) is False
                else "this model takes no position ids"
            )
            raise InvalidRequest(
                f"{why}; the frontend's multimodal positions cannot be applied"
            )
        if request.positions is not None and self._positions_before:
            # The decode reads the key blocks of the prompt's last tokens at
            # their index plus the delta (the trunk's `rope_offset`).
            n = len(request.tokens)
            k = min(self._positions_before + 1, n)
            tail = mx.array(request.positions)[:, n - k :]
            if not mx.all(tail == mx.arange(n - k, n) + request.rope_delta).item():
                raise InvalidRequest(
                    f"the prompt's last {k} tokens must sit at their index plus "
                    "rope_delta: this model's decode reads their positions that "
                    f"way, so an image must end {k} tokens or more before the "
                    "prompt does"
                )
        p = request.sampling
        # These raise inside the sampler, i.e. inside the worker.
        if not 0.0 <= p.xtc_probability <= 1.0 or not 0.0 <= p.xtc_threshold <= 0.5:
            raise InvalidRequest(
                "xtc_probability must be in [0, 1], xtc_threshold in [0, 0.5]"
            )
        if not 0.0 <= p.min_p <= 1.0:
            raise InvalidRequest("min_p must be in [0, 1]")
        if p.min_tokens_to_keep < 1:
            raise InvalidRequest("min_tokens_to_keep must be at least 1")
        if p.temperature < 0:
            raise InvalidRequest("temperature must not be negative")
        vocab = self.vocab_size
        if vocab is None:
            # The ids of the prompt are the tokenizer's, or the server refused them.
            unchecked = {"logit_bias": p.logit_bias}
            # A greedy request runs none of the filters.
            if not is_greedy(p):
                unchecked |= {
                    "top_k": p.top_k > 0,
                    "min_tokens_to_keep": p.min_p > 0 and p.min_tokens_to_keep > 1,
                    "xtc_probability": p.xtc_special_tokens,
                }
            for name, given in unchecked.items():
                if given:
                    raise InvalidRequest(
                        f"{name} is not served: the vocabulary size of this model, "
                        "which it is checked against, is unknown"
                    )
            return
        # Out-of-range ids reach an unchecked gather on the GPU; a top_k at or
        # above the vocabulary raises inside the sampler and kills the worker.
        if any(not (0 <= t < vocab) for t in request.tokens):
            raise InvalidRequest(f"token ids must be in [0, {vocab})")
        if request.sampling.top_k >= vocab:
            raise InvalidRequest(f"top_k must be below the vocabulary size {vocab}")
        if request.sampling.min_tokens_to_keep > vocab:
            # min_p keeps that many by argpartition, which rejects more than
            # the vocabulary holds - inside the worker.
            raise InvalidRequest(
                f"min_tokens_to_keep must not exceed the vocabulary size {vocab}"
            )
        if request.top_logprobs > vocab:
            raise InvalidRequest(f"top_logprobs must not exceed the vocabulary {vocab}")
        if any(not (0 <= t < vocab) for t in request.sampling.xtc_special_tokens):
            raise InvalidRequest(f"xtc_special_tokens must be in [0, {vocab})")
        bias = request.sampling.logit_bias or {}
        if any(not (0 <= t < vocab) for t in bias):
            raise InvalidRequest(f"logit_bias token ids must be in [0, {vocab})")
        for seq in request.stop_sequences:
            if any(not (0 <= t < vocab) for t in seq):
                raise InvalidRequest(f"stop sequence token ids must be in [0, {vocab})")

    def _request_cancel(self, request_id: str) -> None:
        with self._lock:
            self._cancelled.add(request_id)

    def _prompt_batch_class(self):
        """The prefill class: the one that runs the trunk without the lm_head
        and serves image spans and the draft head, whenever the model
        exposes its trunk; a model that does not keeps upstream's prefill
        (and cannot serve images)."""
        try:
            trunk(self.model)
        except ValueError:
            return None
        return PrimingPromptBatch.bound(
            lambda uid: self._spans.get(uid, ()),
            lambda uid: self._positions.get(uid, (None, 0))[0],
        )

    def _may_speculate(self, uid: int, tokens: int) -> bool:
        """Whether the row may draft in a cycle of `tokens` now: the row was
        admitted with a proposer, and its thinking budget, if any, cannot
        change state within the cycle, up to an opener (`_ends_run`) - the verify runs the processors per
        position, but a force that would arm inside the block must not be
        skipped over. A row that may not commits one token of the block."""
        if uid not in self._spec_coupling:
            return False
        if self._never_drafts(uid):
            return False  # see IMAGE_ROWS_PLAIN
        thinking = self._budgets.get(uid)
        return thinking is None or thinking.stable_for(tokens)

    def _ends_run(self, uid: int, token: int) -> bool:
        """Whether the row's thinking budget has to see `token` before the run
        goes on: it can open a block."""
        thinking = self._budgets.get(uid)
        return thinking is not None and thinking.may_open(token)

    def _never_drafts(self, uid: int) -> bool:
        """A row `_may_speculate` rules out for its whole life (IMAGE_ROWS_PLAIN)."""
        return bool(self._positions_before) and uid in self._positions

    def _speculative_health(self) -> dict:
        out = {**self.speculator.describe(), "active": self.alive}
        # Whether a row with image positions may draft; only a trunk that
        # can rotate by such positions has rows the rule decides on.
        if self._image_rows:
            out["image_rows"] = (
                {"draft": False, "reason": IMAGE_ROWS_PLAIN}
                if self._positions_before
                else {"draft": True, "reason": None}
            )
        return out

    def _death_message(self) -> str:
        if isinstance(self._error, LimitTooLow):
            return str(self._error)
        if self._error is not None:
            return f"engine worker died: {self._error!r}"
        if self._thread is None:
            return "engine not started"
        return "engine worker stopped"

    # -- health -----------------------------------------------------------

    @staticmethod
    def _count(gen: BatchGenerator | None) -> dict:
        names = ("starved_calls", "stalled_calls", "block_stalls", "parked_rows")
        return {
            "counters": None if gen is None else asdict(gen._counters),
            **{name: getattr(gen, name, 0) for name in names},
        }

    def health(self) -> dict:
        gen = self._gen
        counted = self._counted if gen is None else self._count(gen)
        in_flight, queued = self._running_and_waiting()
        return {
            "alive": self.alive,
            "memory": memory_snapshot(),
            # None: only the device limits what the process holds.
            "memory_limit": self.memory_limit
            and {**self.memory_limit.describe(), "paused": len(self._paused)},
            "error": repr(self._error) if self._error else None,
            "uptime_s": (
                round(time.monotonic() - self._started_at, 1)
                if self._started_at
                else 0.0
            ),
            "in_flight": in_flight,
            "queued": queued,
            "max_queued": self.max_queued,
            "rejected_queue_full": self._rejected_queue_full,
            "last_step_age_s": (
                round(time.monotonic() - self._last_step, 3)
                if self._last_step
                else None
            ),
            "counters": counted["counters"],
            # Guarded prefill calls that ran (VENDORED.md, scheduler); a guarded
            # call the valve held back is not counted.
            "prefill_starved_calls": counted["starved_calls"],
            "prefill_valve": {
                **self.prefill_valve.describe(),
                "stalled_rounds": counted["stalled_calls"],
                "refused": self.stalls_refused,
                # Rounds a prompt alone at an image block found no room, and
                # prompts parked for a block to fit: all so far, and now.
                "block_stalled_rounds": counted["block_stalls"],
                "parked_rows": counted["parked_rows"],
                "parked": len(gen._parked) if gen is not None else 0,
            },
            "batching": {
                **self.batching,
                "decode_buffer": self.decode_buffers.describe(),
            },
            # What the last prefill call read, and what kept it from reading more.
            "prefill_call": None if gen is None else gen.last_prefill,
            # What sizes the calls by their time; None where the slice is set.
            "prefill_pace": self.prefill_pace and self.prefill_pace.describe(),
            # Kinds of block with fused kernels; None: the model has no such block.
            "kernels": self.kernels,
            # What the generator wired at start (None on a device without a
            # recommended working set) and what it found before.
            "wired_limit": {
                "recommended": mx.device_info().get("max_recommended_working_set_size"),
                "before": getattr(gen, "_old_wired_limit", None),
            },
            "max_context": self.max_context,
            "kv": {
                "policy": self.kv_policy.describe(),
                # What the last batch was built from, layer by layer.
                "applied": self._applied_caches,
                "notice": self._kv_notice,
                # Layers the policy may quantize, and the ones it must not,
                # each with the reason (sinks, MLA, sliding window, recurrent, no
                # attention).
                "quantizable_layers": self._kv_quantizable,
                "exceptions": self._kv_exceptions,
            },
            "prompt_cache": {
                **self.prefix_store.describe(),
                "store_failures": self.store_failures,
                "checkpoints_given_up": self.checkpoints_given_up,
                # The store on disk: None without --prompt-cache-dir.
                "persistent": self._persist_health(),
            },
            "sampling": self._samplers.describe(),
            # None: no proposer asked for, every row decodes plainly.
            "speculative": (
                self._speculative_health() if self.speculator is not None else None
            ),
            "ngram_table": self.ngram_table and asdict(self.ngram_table),
            # None: every weight is in memory.
            "streamed": (
                {name: part.describe() for name, part in self.streamed.items()}
                if self.streamed
                else None
            ),
        }

    def _persist_zero(self) -> dict:
        return {
            "dir": self.prompt_cache_dir,
            "namespace": None,
            "loading": False,
            "loaded_entries": 0,
            "loaded_bytes": 0,
            "load_ms": 0,
            "skipped": {
                "incompatible": 0,
                "partial": 0,
                "corrupt": 0,
                "over_budget": 0,
            },
            "sidecars_dropped": 0,
            "saved_entries": 0,
            "saved_bytes": 0,
            "save_ms": 0,
            "save_skipped_entries": 0,
            "save_skipped_no_space": 0,
            "save_skipped_over_cap": 0,
            "last_save": None,
            "disk_cap_bytes": self.prompt_cache_disk_bytes,
            "budget_wait_ms": 0,
            "namespaces_evicted": 0,
            "namespace_bytes_evicted": 0,
            "sweep_skipped_deadline": 0,
            "disk_bytes": 0,
            "disk_bytes_total": 0,
            "other_namespaces": 0,
            "failures": 0,
        }

    def _persist_health(self) -> dict | None:
        if self._persist is None:
            return None
        return {
            **self._persist,
            "skipped": dict(self._persist["skipped"]),
        }

    # -- the store on disk ------------------------------------------------

    def _lock_namespace(self) -> int:
        """The namespace from the identity, the policy and the layout the
        warm-up built; held for the worker's lifetime. Before the
        readiness, so a held namespace fails start()."""
        parts = persist.namespace_parts(
            self.cache_identity, self.kv_policy, self._applied_caches
        )
        self._namespace_parts = parts
        self._namespace = persist.namespace(parts)
        self._persist["namespace"] = self._namespace[:12]
        self._persist["loading"] = True
        return persist.lock_namespace(self.prompt_cache_dir, self._namespace)

    def _note_sweep(self, sw: persist.SweepReport) -> None:
        p = self._persist
        p["budget_wait_ms"] += sw.waited_ms
        p["namespaces_evicted"] += sw.evicted
        p["namespace_bytes_evicted"] += sw.evicted_bytes
        p["sweep_skipped_deadline"] += 1 if sw.skipped_deadline else 0
        p["disk_bytes"] = sw.own_bytes
        p["disk_bytes_total"] = sw.total_after
        p["other_namespaces"] = sw.other_namespaces

    def _load_persistent(self) -> None:
        """The folder into the store, after the readiness: a request that
        arrives meanwhile waits in the inbox. Then the sweep, with a
        deadline of its own."""
        p = self._persist
        try:
            report = persist.load_store(
                self.prefix_store,
                self.prompt_cache_dir,
                self._namespace,
                self._namespace_parts,
                self.model_key,
                self.cache_identity.get("head_digest"),
                logger,
                vision=self.cache_identity.get("vision"),
                classes=persist.class_tree(
                    for_store(make_request_cache(self.model, self.kv_policy))
                ),
                exact=not self._takes_fast_states,
                room=None if self.memory_limit is None else self.memory_limit.left(),
                # With exact checks an entry may be cut and copied as it is read.
                admits=lambda size: self._has_room_for(
                    size if self._takes_fast_states else 2 * size
                ),
            )
        except Exception:  # noqa: BLE001 - counted; the engine serves cold
            p["failures"] += 1
            logger.exception(
                "prompt cache: loading from %s failed", self.prompt_cache_dir
            )
        else:
            p["loaded_entries"] = report.entries
            p["loaded_bytes"] = report.bytes
            p["load_ms"] = report.ms
            for name in ("incompatible", "partial", "corrupt", "over_budget"):
                p["skipped"][name] += getattr(report, name)
            p["sidecars_dropped"] += report.sidecars_dropped
            p["failures"] += report.failures
            p["disk_bytes"] = report.disk_bytes
            logger.info(
                "prompt cache: loaded %d entries (%.1f MB) in %d ms from %s, "
                "skipped %d/%d/%d/%d (incompatible/partial/corrupt/over budget)",
                report.entries,
                report.bytes / 2**20,
                report.ms,
                self.prompt_cache_dir,
                report.incompatible,
                report.partial,
                report.corrupt,
                report.over_budget,
            )
        try:
            sw = persist.sweep(
                self.prompt_cache_dir,
                self._namespace,
                self.prompt_cache_disk_bytes,
                persist.monotonic() + persist.LOCK_WAIT_S,
                logger,
            )
        except Exception:  # noqa: BLE001 - counted; the cap waits for the next run
            p["failures"] += 1
            logger.exception(
                "prompt cache: the sweep of %s failed", self.prompt_cache_dir
            )
        else:
            self._note_sweep(sw)
        p["loading"] = False

    def _save_persistent(self) -> None:
        p = self._persist
        try:
            report = persist.save_store(
                self.prefix_store,
                self.prompt_cache_dir,
                self._namespace,
                self._namespace_parts,
                self.prompt_cache_save_seconds,
                self.prompt_cache_disk_bytes,
                logger,
                head_digest=self.cache_identity.get("head_digest"),
                vision=self.cache_identity.get("vision"),
            )
        except Exception:  # noqa: BLE001 - counted; the old state stays published
            p["failures"] += 1
            logger.exception("prompt cache: saving to %s failed", self.prompt_cache_dir)
            return
        p["saved_entries"] = report.entries
        p["saved_bytes"] = report.bytes
        p["save_ms"] = report.ms
        p["save_skipped_entries"] += report.skipped_entries
        p["save_skipped_no_space"] += report.skipped_no_space
        p["save_skipped_over_cap"] += report.skipped_over_cap
        p["failures"] += report.failures
        p["disk_bytes"] = report.disk_bytes
        if report.sweep is not None:
            # The last step: before it a save ends where nothing could be written.
            p["last_save"] = datetime.now(UTC).isoformat(timespec="seconds")
            self._note_sweep(report.sweep)
        logger.info(
            "prompt cache: saved %d entries (%.1f MB) in %d ms to %s, skipped %d",
            report.entries,
            report.bytes / 2**20,
            report.ms,
            self.prompt_cache_dir,
            report.skipped_entries,
        )

    # -- the worker -------------------------------------------------------

    def _run(self) -> None:
        try:
            self._loop()
        except BaseException as e:  # noqa: BLE001 - the death itself is the finding
            self._error = e
            if not isinstance(e, LimitTooLow):
                traceback.print_exc()
            self._wind_down(e)
        else:
            self._wind_down(RuntimeError("engine stopped"))
        finally:
            # After the clients have their error: a read that hangs holds this up.
            for part in self.streamed.values():
                part.close()

    def _wind_down(self, error: BaseException) -> None:
        """Every end of the worker: hand back the classes, fail what waits."""
        self._hand_back_kernels()
        if self._persist is not None:
            # Also an end in the lock wait or during the load.
            self._persist["loading"] = False
        self._fail_everything(error)

    def _hand_back_kernels(self) -> None:
        """The caller's model gets back the classes this start swapped."""
        if self._exact_swapped is None:
            return
        exact.uninstall(self._exact_swapped)
        exact.release(self.model)
        report = self.speculator.exact
        if report is not None and report.get("path") == "kernels":
            self.speculator.exact = {
                **report,
                "installed": exact.counts(self.model),
            }
        self._exact_swapped = None

    def _fail_everything(self, error: BaseException) -> None:
        with self._lock:
            self._dead = True
        message = f"engine worker died: {error!r}"
        if self._admitting is not None:
            self._admitting.put(EngineDead(message))
            self._admitting = None
        with self._lock:
            streams = list(self._live.values())
            self._live.clear()
        for stream in streams:
            stream.put(EngineDead(message))
        self._paused.clear()
        self._returned.clear()
        self._bookkeeping.clear()
        self._stride.clear()
        self._budgets.clear()
        self._observed.clear()
        self._spec_coupling.clear()
        self._spans.clear()
        self._positions.clear()
        while True:
            try:
                stream = self._inbox.get_nowait()
            except queue.Empty:
                break
            stream.put(EngineDead(f"engine worker died: {error!r}"))

    def _next_request(self, wait_s: float) -> ResultStream | None:
        """The next request of the inbox, `_admitting` from here on: under one
        lock, so that it counts as open all the way to `_live`."""
        with self._arrived:
            if wait_s and self._inbox.empty():
                self._arrived.wait(wait_s)
            try:
                self._admitting = self._inbox.get_nowait()
            except queue.Empty:
                self._admitting = None
            return self._admitting

    def _admit(
        self, gen: BatchGenerator, stream: ResultStream, paused: Paused | None = None
    ) -> None:
        """Into the queue; what the prompt goes on from is looked up as it comes in
        (`_start_of`). `paused`: the answer that comes back."""
        req = stream.request
        text, left = req.tokens, stream.completion_cap
        try:
            # Whoever reads the queue takes the key from here: a digest or a token
            # that is none ends this request, not the worker.
            hash(tuple(req.cache_key))
            stop = StopSequences(req.stop_sequences or None)
            processors = _logits_processors(req.sampling)
            sampler = self._samplers.get(req.sampling)
            coupling = self._coupling_of(req.sampling, sampler)
            thinking = None
            if paused is not None:
                text, left = paused.text, paused.tokens_left
                sampler, processors = paused.sampler, paused.processors
                coupling, thinking = paused.coupling, paused.thinking
            elif req.reasoning is not None:
                # The tracker always runs, for the flags; it touches the
                # logits only when there is a budget to enforce.
                thinking = ThinkingBudget(
                    replace(req.reasoning, max_tokens=stream.reasoning_cap)
                )
                if stream.reasoning_cap is not None:
                    processors = [*processors, thinking]
            (uid,) = gen.insert(
                [list(text)],
                max_tokens=[left],
                caches=[[]],
                samplers=[sampler],
                logits_processors=[processors],
                stop_sequences=[stop],
            )
        except Exception as e:  # noqa: BLE001 - one bad request, not the worker
            if paused is not None:
                paused.forget_file()
            stream.put(e)
            return
        if paused is not None:
            self._returned[uid] = paused
        # The handler threads count `_live` under the lock (admission,
        # health); the worker changes it under the same lock.
        with self._lock:
            self._live[uid] = stream
            self._admitting = None
        if req.spans:
            self._spans[uid] = tuple(req.spans)
        if req.positions is not None:
            positions = continued(mx.array(req.positions), len(text), req.rope_delta)
            self._positions[uid] = (positions, req.rope_delta)
        if thinking is not None:
            self._budgets[uid] = thinking
        if self.speculator is not None:
            self._spec_coupling[uid] = coupling

    def _coupling_of(self, p: SamplingParams, sampler: Any) -> SeededSampler | None:
        """What a verify cycle draws with: a greedy row is verified by argmax; a
        sampled one draws under keys per position, through the seeded sampler it
        has anyway or one seeded here - the plain steps of an unseeded row keep
        the shared sampler, its draws inside a cycle come from the engine's own
        stream, both exact draws from the same distribution."""
        if self.speculator is None or is_greedy(p):
            return None
        if isinstance(sampler, SeededSampler):
            return sampler
        # A host draw: mx.random.randint is int32 and cannot reach 2**62.
        return SeededSampler(p, seed=secrets.randbits(62))

    def _queue(self) -> list[tuple[int, Any, list[int]]]:
        """The prompts that wait, as the prompt cache asks for them."""
        waiting = () if self._gen is None else self._gen._unprocessed_sequences
        return [
            (uid, self.model_key, self._live[uid].request.cache_key)
            for uid, *_ in waiting
            if uid in self._live
        ]

    def _cached(self, uid: int) -> Hit | None:
        """What is cached of a prompt, or of an answer that comes back."""
        request, paused = self._live[uid].request, self._returned.get(uid)
        if paused is None:
            return self.prefix_store.fetch(self.model_key, request.cache_key)
        if paused.path is not None:
            try:
                return paused.read(self._has_room_for)
            except persist.NoRoomForEntry:
                if self._gen._generation_batch.uids:
                    raise  # it waits on until one of them has ended
                self._say_read_again("its caches had no room in memory")
            except Exception as e:  # noqa: BLE001 - slower, and the answer goes on
                self._say_read_again("its file could not be read", e)
            paused.forget_file()
        key = self._store_key(request, paused.text)
        return self.prefix_store.fetch(self.model_key, key)

    def _text(self, uid: int) -> list[int]:
        """What a prompt that waits reads: of an answer that paused all of it."""
        paused = self._returned.get(uid)
        return list(self._live[uid].request.tokens) if paused is None else paused.text

    def _has_room_for(self, size: float) -> bool:
        """Whether `size` bytes that only save time have room under the memory limit."""
        limit = self.memory_limit
        return limit is None or not size or limit.admits(int(size))

    def _start_of(self, uid: int) -> PromptStart | None:
        """What a prompt that could come in goes on from, by what the prompt cache
        has now. None ends its request, not the worker."""
        boundaries, tokens = self._live[uid].request.boundaries, self._text(uid)
        try:
            hit = self._cached(uid)
            if hit is None:
                cache, covered = make_request_cache(self.model, self.kv_policy), 0
            else:
                cache, covered = hit.cache, hit.covered
                if uid not in self._returned or covered + 1 < len(tokens):
                    # The store keeps layers quantized; an exact prefill wants
                    # them back at model precision for the tokens it adds.
                    cache = for_prefill(cache, self.kv_policy)
            # Segments end where a checkpoint is wanted; the generator reports
            # each end, and the last token always stands alone.
            ends = {b for b in boundaries if covered < b < len(tokens)}
            ends = [covered, *sorted(ends), len(tokens)]
            segments = [tokens[a:b] for a, b in pairwise(ends)]
        except persist.NoRoomForEntry:
            self._read_again(self._gen, uid)
            return None
        except Exception as e:  # noqa: BLE001 - one bad request, not the worker
            self._fail_waiting(uid, e)
            return None
        begin = partial(self._start, uid, hit)
        return PromptStart(segments, cache, tokens[:covered], begin)

    def _start(self, uid: int, hit: Hit | None) -> bool:
        """The prompt comes in; False when it cannot, which ends its request."""
        stream, paused = self._live[uid], self._returned.get(uid)
        tokens = self._text(uid)
        covered, carried = (0, {}) if hit is None else (hit.covered, hit.checkpoints)
        if self.speculator is not None:
            # The head's history over the prompt: resumed from the store
            # when it has one at the position the prefill starts, primed
            # over the rest by the prefill. The tokens are the whole
            # prompt, the covered prefix included.
            history = carried.get(covered, {}).get(HEAD)
            try:
                self._begin(uid, tokens, history, covered)
            except Exception as e:  # noqa: BLE001 - this row's, not the worker's
                self._fail_waiting(uid, e)
                return False
        if paused is None:
            self.prefix_store.took(self.model_key, hit)
        # Copies of the store's own checkpoint dicts: a sidecar written into
        # a row's checkpoints must never land in the entry it came from.
        checkpoints = {p: dict(c) for p, c in carried.items()}
        origin = None
        if paused is not None:
            origin = paused.origin
            fast_from = earliest(paused.fast_from, hit and hit.fast_from)
            if fast_from is not None:
                origin = (origin or Origin(None, 0))._replace(fast_from=fast_from)
        elif hit is not None:
            origin = Origin(hit.key, hit.shared, hit.question, hit.fast_from)
        self._bookkeeping[uid] = (covered, checkpoints, origin)
        self._stride[uid] = []
        if paused is None:
            stream.prompt_cached = covered
            stream.put(PromptProgress(0, len(tokens) - covered, covered))
        return True

    def _fail_waiting(self, uid: int, error: Exception) -> None:
        """A prompt that cannot start ends with `error`; the scheduler drops it."""
        with self._lock:
            stream = self._live.pop(uid)
        self._forget_paused(self._gen, uid)
        self._budgets.pop(uid, None)
        self._forget_row(uid)
        stream.put(error)

    def _checkpoint(
        self, gen: BatchGenerator, uid: int, position: int, windows: bool = True
    ) -> None:
        """Snapshot the recurrent layers of one sequence at a boundary, and
        its sliding-window layers too - those cost the whole window per
        layer, so a stride checkpoint inside a long turn leaves them out."""
        found = gen._find_uids([uid]).get(uid)
        if found is None:
            return
        stage, idx = found
        if stage == 0:
            return
        if stage == 1:
            batch = gen._prompt_batch
        elif stage == 3:
            batch, idx = gen._parked[idx], 0
        else:
            batch = gen._generation_batch
        caches = batch.prompt_cache
        rec = recurrent_layers(caches)
        win = window_layers(caches) if windows else []
        size = sum(caches[i].nbytes for i in (*rec, *win)) / len(batch)
        if not self._has_room_for(size):
            return
        # extract() copies the row, a window's in temporal order.
        snap = {i: caches[i].extract(idx).cache for i in rec}
        for i in win:
            snap[i] = snapshot_window(caches[i].extract(idx))
        for arrays in snap.values():
            mx.eval(*[a for a in arrays if isinstance(a, mx.array)])
        if windows and self.speculator is not None:
            # The draft head's history up to here, a sidecar of the entry:
            # a request that resumes at this boundary drafts with it.
            head = self.speculator.proposer.snapshot(uid)
            if head is not None:
                snap[HEAD] = head
        if not snap:
            return
        self._bookkeeping[uid][1][position] = snap

    @staticmethod
    def _store_key(request: GenerationRequest, tokens: list[int]) -> list[int]:
        """What the store files a finished (or cut) row under: the request's
        cache key (image spans as digests) over the prompt positions the
        row computed - a prefill cut short by a cancel holds fewer than the
        prompt, and the entry's length is the key's - plus what was
        generated, keyed as the next turn's prompt will key it."""
        n = len(request.tokens)
        return request.cache_key[: min(len(tokens), n)] + [
            request.continuation_key(t, n + k) for k, t in enumerate(tokens[n:])
        ]

    def _head_checkpoint(self, uid: int, checkpoints: dict, position: int) -> None:
        """The draft head's history at the end of a row, next to the entry's
        end state: the next turn of the conversation resumes it whole."""
        if self.speculator is None:
            return
        head = self.speculator.proposer.snapshot(uid)
        if head is not None:
            checkpoints.setdefault(position, {})[HEAD] = head

    def _stride_checkpoint(self, gen: BatchGenerator, uid: int, position: int) -> None:
        """A checkpoint at the end of the first call behind every
        ``checkpoint_stride`` tokens of prefill, one for a call that is wider;
        beyond the cap the one with the smallest gap to its predecessor goes,
        never the newest."""
        stride = self.checkpoint_stride
        if stride <= 0:
            return
        taken = self._stride.get(uid)
        if taken is None:
            return
        covered, checkpoints, _ = self._bookkeeping[uid]
        last = max([covered, *taken])
        if position // stride <= last // stride or position in checkpoints:
            return
        if any(s.start < position < s.end for s in self._spans.get(uid, ())):
            return  # never inside an image: a cut there would split it
        self._checkpoint(gen, uid, position, windows=False)
        if position not in checkpoints:
            return  # a plain model: nothing was stored
        taken.append(position)
        while len(taken) > self.checkpoint_stride_max:
            gaps = [(taken[i] - taken[i - 1], i) for i in range(1, len(taken) - 1)]
            if not gaps:
                break
            _, i = min(gaps)
            checkpoints.pop(taken.pop(i), None)

    def _drop_cancelled(self, gen: BatchGenerator) -> None:
        with self._lock:
            if not self._cancelled:
                return
            ids = set(self._cancelled)
            self._cancelled.clear()
            # All at once and before they leave the generator: one that waits
            # there no more would count as running.
            uids = [u for u, s in self._live.items() if s.request.request_id in ids]
            streams = [self._live.pop(u) for u in uids]
        if not uids:
            return
        for stream in streams:
            stream.put(None)
        has_read = not set(uids).isdisjoint(gen._prompt_batch.uids)
        # What was computed so far is worth keeping: a retry of the same
        # prompt continues from here instead of from the last stored entry.
        try:
            partial = gen.remove(uids, return_prompt_caches=True)
        except TypeError:
            # A row admitted but never prefilled holds empty caches, which
            # extract() cannot slice; nothing computed, nothing to keep.
            # extract runs before any mutation, so the plain remove is safe.
            partial = {}
            gen.remove(uids)
        self._check_rows()
        self._let_go_of_rows(gen)
        for u, stream in zip(uids, streams, strict=True):
            self._forget_paused(gen, u)
            covered, checkpoints, origin = self._bookkeeping.pop(u, (0, {}, None))
            self._stride.pop(u, None)
            self._budgets.pop(u, None)
            self._observed.pop(u, None)
            got = partial.get(u)
            fast_from = self._fast_from(u, origin)
            if got is not None:
                self._head_checkpoint(u, checkpoints, len(got[1]))
            self._forget_row(u)
            if got is None:
                continue
            cache, tokens = got
            if len(tokens) <= covered:
                continue  # nothing new beyond what the store already had
            try:
                read, cache = cache, for_store(cache)
                pairs = zip(leaves(cache), leaves(read), strict=True)
                copies = [c for c, old in pairs if c is not old]
                if not self._has_room_for(sum(c.nbytes for c in copies)):
                    continue
                request, key = stream.request, self._store_key(stream.request, tokens)
                if request.system_end and len(tokens) >= len(request.tokens):
                    # The answer ended at a stop string, as far as anyone
                    # knows here: as for a finished row (_store_finished).
                    self.prefix_store.insert_prefix(
                        self.model_key,
                        key,
                        cache,
                        checkpoints,
                        request.system_end,
                        fast_from=fast_from,
                    )
                self.prefix_store.insert(
                    self.model_key,
                    key,
                    cache,
                    checkpoints=checkpoints,
                    cache_type="assistant",
                    resume_at=request.resume_at,
                    turn=self._turn(request, origin),
                    origin=origin,
                    fast_from=fast_from,
                )
            except Exception:  # noqa: BLE001 - a lost partial is no failure
                traceback.print_exc()
        if has_read:
            # Rows that wait for the copy of their caches hold the buffers of the one
            # that left. No call read them yet: they come in again.
            for uid in reversed(gen.rows_waiting):
                self._read_again_next(gen, uid)
        # The step on its way ended meanwhile: the next one is no price.
        gen._generation_batch.paused(is_idle=False)

    def _let_go_of_rows(self, gen: BatchGenerator) -> None:
        """After rows left: when none of the others reads a prompt, nobody takes
        what was read ahead."""
        if self._ahead is None or gen._currently_processing or gen._parked:
            return
        self._ahead.let_go()

    def _check_rows(self) -> None:
        """Before a cache goes to the store, or a check of the start counts: the
        forwards on their way may go on without their rows."""
        if self._ahead is not None:
            self._ahead.check()

    def _on_step(self, step) -> None:
        """One decode step's responses, from inside the generator before the
        next step: every budget observes its token now, so a forced close
        arms in time and a speculative cycle judges `stable_for` on the
        current count - not after a run of steps that shared the worker
        with a prefill."""
        for r in step:
            thinking = self._budgets.get(r.uid)
            if thinking is None:
                continue
            before = thinking.reasoning_tokens
            thinking.observe(r.token, r.finish_reason)
            self._observed.setdefault(r.uid, collections.deque()).append(
                (
                    thinking.last_forced,
                    thinking.thinking_truncated,
                    thinking.in_reasoning,
                    thinking.last_suppressed,
                    thinking.reasoning_tokens - before,
                )
            )

    def _deliver_drawn(self, gen: BatchGenerator, stream: ResultStream, drawn) -> None:
        """The token that an answer had drawn when it paused goes out. No step of the
        generator counts it."""
        self._on_step([drawn])
        self._deliver(stream, drawn)
        gen._counters.generation_tokens += 1

    def _deliver(self, s: ResultStream, r) -> None:
        """The token of a decode response to whoever reads the stream."""
        # The budget saw this token in _on_step, before the step
        # after it ran; what it said then is this token's.
        seen = self._observed.get(r.uid)
        forced, truncated, in_reasoning, suppressed, counted = (
            seen.popleft() if seen else (False, False, False, False, 0)
        )
        cut = r.finish_reason == "length"
        s.put(
            TokenEvent(
                token=r.token,
                logprob=float(r.logprobs[r.token].item()),
                finish_reason=r.finish_reason,
                top_logprobs=(
                    top_logprobs(r.logprobs, s.request.top_logprobs)
                    if s.request.top_logprobs
                    else None
                ),
                thinking_truncated=truncated,
                response_truncated=cut and not in_reasoning,
                forced=forced,
                suppressed=suppressed,
                reasoning_counted=counted,
            )
        )

    @staticmethod
    def _turn(request: GenerationRequest, origin: Origin | None) -> Turn | None:
        """Where the turn stands that this request adds to its conversation; None for
        a prompt that says of no turn where it is."""
        if not (request.answer_start or request.resume_at):
            return None
        # The same prompt again starts from its end but one token, and so does the
        # answer of a template that writes nothing to open it.
        last = len(request.tokens) - 1
        answer = min(request.answer_start or request.resume_at, last)
        is_known = request.resume_at and not request.in_loop
        question = min(request.resume_at, last) if is_known else None
        if question is None and origin is not None and origin.question is not None:
            # A step of a loop of tools has the question of the step before it, which
            # ends at the last boundary.
            earlier = sorted(request.boundaries)[:-1]
            if all(boundary < origin.question for boundary in earlier):
                question = origin.question
        return Turn(answer, question, request.follows_answer)

    def _fast_from(self, uid: int, origin: Origin | None) -> int | None:
        """`Entry.fast_from` of a row: its own first fast verify, or that of the
        entry it started from."""
        own = None if self.speculator is None else self.speculator.fast_from.get(uid)
        return earliest(own, None if origin is None else origin.fast_from)

    def _store_finished(
        self, s: ResultStream, r, checkpoints: dict, origin: Origin | None
    ) -> None:
        """A finished row into the prefix store, plus its system block as an
        entry of its own when the request marked one."""
        stored = for_store(r.prompt_cache)
        tokens = self._store_key(s.request, list(r.all_tokens))
        self._head_checkpoint(r.uid, checkpoints, len(tokens))
        fast_from = self._fast_from(r.uid, origin)
        if s.request.system_end:
            # The system block as its own entry, so that the expensive prefix
            # outlives the conversations behind it (`PrefixStore._drop_one` says
            # what goes first). Before the conversation, which must fit beside it.
            self.prefix_store.insert_prefix(
                self.model_key,
                tokens,
                stored,
                checkpoints,
                s.request.system_end,
                fast_from=fast_from,
            )
        self.prefix_store.insert(
            self.model_key,
            tokens,
            stored,
            checkpoints=checkpoints,
            cache_type="assistant",
            resume_at=s.request.resume_at,
            turn=self._turn(s.request, origin),
            origin=origin,
            fast_from=fast_from,
        )

    def _give_up_checkpoint(self) -> bool:
        """One checkpoint of a row that runs goes: the oldest first, then the ends of
        system blocks, which serve other conversations too, and last those that a next
        turn starts from. The answers go on as they are. False: none is left."""
        points = []
        for uid, row in self._bookkeeping.items():
            request = self._live[uid].request
            start = next_start(list(row[1]), request.resume_at)
            points += [(p == start, p == request.system_end, p, uid) for p in row[1]]
        if not points:
            return False
        *_, position, uid = min(points)
        del self._bookkeeping[uid][1][position]
        self.checkpoints_given_up += 1
        self._enter("frees")
        logger.info(
            "a row gave up its checkpoint at token %d for want of memory; "
            "its memory is free when no other row shares it",
            position,
        )
        return True

    def _relieve_stall(self, gen: BatchGenerator) -> None:
        """The valve let nobody prefill this round: the rows read ahead go, which
        can be read again, or one store entry or checkpoint goes (memory the
        prefill may have), or the prompt is held while something decodes (its finish
        frees memory), and only a round with none of them counts and lets the worker
        sleep. After STALL_ROUNDS such rounds the prefilling row with the least to
        read again starts again when the others are done, each before any does
        twice. A row alone starts again where that takes less: without the copy of
        its cached prefix, which is larger while a prompt is read when the entry is
        quantized. Else it is refused with a 400 rather than holding every prompt
        behind it for ever. A block stall counts only when it says so (`counts`)."""
        if self._ahead is not None and self._ahead.ahead_bytes:
            gen.stall_streak = 0
            has_answers = len(gen._generation_batch) > 0
            self._ahead.give_back(0 if has_answers else STALL_SLEEP_S)
            if has_answers and self._ahead.ahead_bytes:
                # The read at hand has not ended: answers do not wait for a disk.
                gen.hold_prefill(STALL_SLEEP_S)
            return
        if self._evict_one(entries_only=True):
            gen.stall_streak = 0
            return
        gave_up = self._give_up_checkpoint()
        if not gave_up:
            self._enter("waits")
        if len(gen._generation_batch) > 0:
            # Also with a checkpoint less: a try behind every step costs time, and
            # drafts get no price.
            gen.stall_streak = 0
            gen.hold_prefill(STALL_SLEEP_S)
            return
        if gave_up:
            gen.stall_streak = 0
            return
        block = gen.block_stall
        if block is not None and not block.counts:
            gen.stall_streak = 0
            time.sleep(STALL_SLEEP_S)
            return
        if gen.stall_streak < STALL_ROUNDS:
            time.sleep(STALL_SLEEP_S)
            return
        batch = gen._prompt_batch
        if not batch.uids:
            return
        # A row that waits at an image block holds its cache as well.
        parked = zip(gen._parked, gen._parked_processing, strict=True)
        lots = [(batch, gen._currently_processing), *((b, [seq]) for b, seq in parked)]
        rows = [
            (seq[1], lot.uids[i], len(lot.tokens[i]), lot)
            for lot, seqs in lots
            for i, seq in enumerate(seqs)
        ]
        has_others, limit = len(rows) > 1, self.memory_limit
        if limit is not None:
            if not has_others and not limit.is_last:
                limit.is_last = True
                return
            copies = [LAYER_TAKES * size for _, size in gen._apart]
            valve = self.prefill_valve
            is_whole = block is not None and block.at_block
            needs = (
                valve.needs_whole(block.need) if is_whole else valve.needs(MIN_WIDTH)
            )
            needs = limit.needs if gen.join_held else max([needs, *copies])
            if self._waits_for_others(gen, needs):
                return
        # The one with the least to read again: the prompt cache is empty by now, a
        # follow-up would read its conversation too. One that started again for
        # others before goes last, so that new prompts cannot hold it back for
        # ever; among equals the last in the queue goes.
        live = self._live
        read, uid, prefilled, lot = min(
            reversed(rows),
            key=lambda row: (live[row[1]].restarts if row[1] in live else 0, row[2]),
        )
        if block is not None and block.at_block:
            whose = "its" if block.uid == uid else "another prompt's"
            why = (
                f"{whose} image block needs {block.need} tokens in one prefill "
                "call, and the prefill valve found no room for them"
            )
        else:
            what = "the copy of its cache" if gen._apart else "the narrowest call"
            what = "its first token" if gen.join_held else what
            why = f"the prefill valve found no room for {what}"
        error = ContextTooLong(
            f"the prompt does not fit in memory beside what is running "
            f"({prefilled} of it prefilled; {why})"
        )
        cached = prefilled - read
        # Alone, what has to go is the cached prefix: its copy that found no room,
        # or its codes. Read from its start the row needs neither.
        is_again = uid in live and (
            has_others
            or cached > 0
            and (bool(gen._apart) or keeps_codes(lot.prompt_cache))
        )
        logger.warning(
            "%s a prompt with %d tokens prefilled, %d of them from the prompt "
            "cache: %s (%s)",
            "read again" if is_again else "refused",
            prefilled,
            cached,
            why,
            self.prefill_valve.reading(),
        )
        gen.stall_streak = 0
        gen.block_stall = None
        if is_again:
            live[uid].restarts += has_others
            paused = None if has_others else self._returned.get(uid)
            if paused is not None and paused.path is not None:
                # To read its text takes less.
                self._say_read_again("its caches had no room in memory")
                paused.forget_file()
            self._read_again_next(gen, uid)
            gen.is_closed = has_others
            return
        if (paused := self._returned.get(uid)) is not None:
            self._deliver_drawn(gen, self._live[uid], replace(paused.drawn, uid=uid))
            self._end_for_memory(gen, uid, len(paused.text))
            return
        self.stalls_refused += 1
        self._end_with(gen, uid, error)

    def _end_with(self, gen: BatchGenerator, uid: int, error: Exception | None) -> None:
        self._forget_paused(gen, uid)
        self._take_out(gen, uid)
        with self._lock:
            stream = self._live.pop(uid, None)
        if stream is not None:
            stream.put(error)

    def _waits_for_others(self, gen: BatchGenerator, needs: float) -> bool:
        """Before the last request ends for want of `needs` bytes: whether others than
        the requests hold them, such as an image that is read. Then it waits."""
        needs += gen.prompt_cache_nbytes
        if not self.memory_limit.is_short_by_others(needs):
            return False
        time.sleep(STALL_SLEEP_S)
        return True

    def _keep_the_limit(self, gen: BatchGenerator) -> None:
        """After a round: makes room for the decode step that had none, or for the
        buffers MLX wants to keep for the steps, which are slower without them."""
        limit = self.memory_limit
        if gen.decode_held:
            self._relieve_decode(gen)
        elif gen.join_held:
            # The prompt waits until an answer ends, unless something makes room.
            if not self._evict_one():
                self._enter("waits")
        elif limit.was_tight:
            limit.was_tight = False
            # To be slower is no reason to read a conversation again.
            self._evict_one(entries_only=True)
        elif not (gen.holds_prompts or gen.is_prefill_held):
            self._settle_stage()

    def _settle_stage(self, is_idle: bool = False) -> None:
        if self.memory_limit.settles(is_idle):
            reading = self.memory_limit.reading()
            logger.info("memory limit: nothing gives way any more (%s)", reading)

    def _evict_one(self, entries_only: bool = False) -> bool:
        """An entry of the prompt cache goes for want of memory. Without `entries_only`
        what was read ahead goes before it, and when none is left a checkpoint of a row
        that runs. False: nothing is left."""
        if not entries_only and self._ahead is not None and self._ahead.ahead_bytes:
            self._ahead.give_back(0)
            if not self._ahead.ahead_bytes:
                return True
        if not self.prefix_store.evict_one():
            return not entries_only and self._give_up_checkpoint()
        if self.memory_limit is not None:
            self.memory_limit.evicted += 1
        self._enter("frees")
        return True

    def _enter(self, stage: str) -> None:
        limit = self.memory_limit
        if limit is not None and limit.enters(stage):
            logger.warning("memory limit: %s (%s)", STAGE_NOTES[stage], limit.reading())

    def _relieve_decode(self, gen: BatchGenerator) -> None:
        """The next decode step has no room under the memory limit. One thing goes,
        then the gate is asked again: what only saves later requests time
        (`_evict_one`); the youngest prompt that is read, which starts again once an
        answer has ended; the youngest answer, which pauses. The last one never does:
        it goes on with the least that it takes, waits for what others hold, and ends
        where it has no room alone."""
        gen.decode_held = False
        if self._evict_one():
            return
        self._enter("waits")
        reading = [*gen._prompt_batch.uids, *(b.uids[0] for b in gen._parked)]
        if reading:
            self._held_for = set(gen._generation_batch.uids)
            gen.holds_prompts = True
            uid = max(reading, key=self._arrival)
            logger.warning(
                "read again a prompt, its memory goes to the answers that are "
                "written (%s)",
                self.memory_limit.reading(),
            )
            if uid in self._live:
                self._live[uid].restarts += 1
            self._read_again_next(gen, uid)
            return
        answers, limit = gen._generation_batch.uids, self.memory_limit
        uid = max(answers, key=self._arrival)
        drawn, _ = self._drawn(gen, uid)
        if drawn.finish_reason is not None:
            # It has its text, and what is stored of it would only take room.
            self._deliver_drawn(gen, self._live[uid], drawn)
            self._end_with(gen, uid, None)
        elif len(answers) > 1:
            self._pause(gen, uid)
        elif not limit.is_last:
            limit.is_last = True
        elif not self._waits_for_others(gen, limit.needs):
            (tokens,) = gen._generation_batch.tokens
            self._deliver_drawn(gen, self._live[uid], drawn)
            self._end_for_memory(gen, uid, len(tokens) + 1)

    def _drawn(self, gen: BatchGenerator, uid: int) -> tuple[Any, Any]:
        """The token of an answer that no step has taken in yet, with the reason where it
        is the last, and its stop sequences behind that token."""
        self._check_rows()
        batch = gen._generation_batch
        i = batch.uids.index(uid)
        token, matcher = batch._next_tokens[i].item(), copy.copy(batch._matchers[i])
        is_last = batch._num_tokens[i] + 1 >= batch.max_tokens[i]
        reason = "length" if is_last else None
        reason = "stop" if matcher.advance(token) else reason
        logprobs = batch._next_logprobs[i]
        return batch.Response(uid, token, logprobs, reason, None, None), matcher

    def _arrival(self, uid: int) -> float:
        stream = self._live.get(uid)
        return float("inf") if stream is None else stream.arrived

    def _end_for_memory(self, gen: BatchGenerator, uid: int, tokens: int) -> None:
        """An answer ends for want of memory: what is written went out, an error
        that says why follows."""
        error = ContextTooLong(
            f"the answer ends here: its {tokens} tokens, prompt included, do not "
            f"fit under the memory limit ({self.memory_limit.reading()})"
        )
        logger.warning("%s", error)
        self.memory_limit.ended += 1
        self._end_with(gen, uid, error)

    def _pause(self, gen: BatchGenerator, uid: int) -> None:
        """An answer gives its memory to the others; `pause` says what stays."""
        drawn, matcher = self._drawn(gen, uid)
        batch, stream = gen._generation_batch, self._live[uid]
        i = batch.uids.index(uid)
        left = batch.max_tokens[i] - batch._num_tokens[i] - 1
        self._enter("pauses")
        kept = {
            "sampler": batch.samplers[i],
            "processors": batch.logits_processors[i],
            "thinking": self._budgets.get(uid),
            "coupling": self._spec_coupling.get(uid),
        }
        started = time.monotonic()
        cache, tokens = gen.remove([uid], return_prompt_caches=True)[uid]
        _, checkpoints, origin = self._bookkeeping.pop(uid)
        kept |= {"origin": origin, "fast_from": self._fast_from(uid, origin)}
        self._head_checkpoint(uid, checkpoints, len(tokens))
        for of_row in (self._stride, self._budgets, self._observed):
            of_row.pop(uid, None)
        self._forget_row(uid)
        entry = Entry(for_store(cache), len(tokens), checkpoints, "assistant")
        kept |= {
            "matcher": matcher,
            "size": entry.nbytes,
            "shapes": shapes(entry.cache),
        }
        paused = Paused(uid, stream, list(tokens), drawn, left, **kept)
        why_not = self._write_paused(paused, entry)
        self._paused.append(paused)
        if stream.back_at is not None and len(tokens) - stream.back_at < RESERVE_TOKENS:
            # It had less room than it seemed: one of the others has to end first.
            self._held_for = set(batch.uids)
        self.memory_limit.pauses += 1
        logger.warning(
            "an answer pauses at %d tokens, %.2f GiB in %.1f s: %s (%s)",
            len(tokens),
            entry.nbytes / 2**30,
            time.monotonic() - started,
            "its text is read again" if why_not else "its caches are on disk",
            self.memory_limit.reading(),
        )
        if why_not:
            self._say_read_again(why_not)

    def _say_read_again(self, why: str, error: Exception | None = None) -> None:
        """An answer does not go on from its caches: no reader of the text sees that, so
        the log says it, once for each reason."""
        if error is not None:
            logger.error("the file of a paused answer", exc_info=error)
        if why not in self._read_again_for:
            self._read_again_for.add(why)
            logger.warning(
                "the text of a paused answer is read again because %s: it can go on in "
                "another way. It goes on as it was with --prompt-cache-dir, where its "
                "file has room and the disk works",
                why,
            )

    def _write_paused(self, paused: Paused, entry: Entry) -> str | None:
        """The caches of a paused answer to disk; else why its text is read again."""
        if self._persist is None or self._namespace is None:
            return "there is no --prompt-cache-dir"
        above_cap = "--prompt-cache-disk-bytes has no room"
        key = self._store_key(paused.stream.request, paused.tokens)
        try:
            folder = persist.namespace_dir(self.prompt_cache_dir, self._namespace)
            until = time.monotonic() + PAUSE_LOCK_WAIT_S
            with persist.budget_lock(self.prompt_cache_dir, until) as is_ours:
                if not is_ours:
                    return "another process holds the lock of --prompt-cache-dir"
                left = self.prompt_cache_disk_bytes - persist.disk_bytes(
                    self.prompt_cache_dir
                )
                if entry.nbytes > left:
                    return above_cap
                if persist.free_bytes(folder) < entry.nbytes * DISK_MARGIN:
                    return "the disk has no room"
                # Other processes count it from here on, and need not wait for the rest.
                paused.reserve(folder, entry.nbytes)
            paused.write(key, entry, self.cache_identity)
            if paused.disk_bytes > left:
                # With its key and its header it is larger than its caches.
                paused.forget_file()
                return above_cap
        except Exception:  # noqa: BLE001 - slower, and the answer goes on
            logger.exception("a paused answer could not be written")
            paused.forget_file()
            return "its file could not be written"
        self.memory_limit.written += paused.disk_bytes
        return None

    def _bring_back(self, gen: BatchGenerator) -> None:
        """The answer that waits longest comes back when it has room, or when
        nothing else runs."""
        if not self._paused or self._returned:
            return
        paused = self._paused[0]
        if not self._may_return(gen, paused):
            return
        waiting = gen._unprocessed_sequences
        before = len(waiting)
        with self._lock:
            self._paused.popleft()
            self._admitting = self._live.pop(paused.uid, None)
        self._admit(gen, paused.stream, paused)
        self._admitting = None
        waiting.rotate(len(waiting) - before)
        gen.returning = set(self._returned)

    def _may_return(self, gen: BatchGenerator, paused: Paused) -> bool:
        """Not beside a prompt that is read, none of which comes in before it. With
        nobody there it waits only for what can go, and comes back then at any rate."""
        if self._held_for or gen._prompt_batch.uids or gen._parked:
            return False
        limit, size = self.memory_limit, max(paused.size, paused.disk_bytes)
        if gen._generation_batch.uids:
            among = gen.beside(_merge_caches([paused.shapes]), 1, RESERVE_TOKENS)
            return limit.has_room(max(among, size), 1)
        for limit.is_last in (False, True):
            if limit.admits(size):
                return True
        return not (
            self._evict_one(entries_only=True) or self._waits_for_others(gen, size)
        )

    def _goes_on(self, gen: BatchGenerator, uid: int) -> None:
        """A row was handed over to decode. An answer that had paused goes on: its
        caches took in the token drawn before, which goes out now."""
        paused = self._returned.pop(uid, None)
        if paused is None:
            return
        gen.returning.discard(uid)
        batch = gen._generation_batch
        batch._matchers[batch.uids.index(uid)] = paused.matcher
        self.memory_limit.resumed += 1
        self.memory_limit.read_again += paused.path is None
        paused.forget_file()
        self._live[uid].back_at = len(paused.tokens)
        logger.info("a paused answer goes on at %d tokens", len(paused.tokens))
        self._deliver_drawn(gen, self._live[uid], replace(paused.drawn, uid=uid))

    def _forget_paused(self, gen: BatchGenerator, uid: int) -> None:
        """Nothing is left of an answer that paused, whether it came back or not."""
        paused = self._returned.pop(uid, None)
        gen.returning.discard(uid)
        for p in [p for p in self._paused if p.uid == uid]:
            self._paused.remove(p)
            paused = p
        if paused is not None:
            paused.forget_file()

    def _let_prompts_in(self, gen: BatchGenerator) -> None:
        """Prompts that were held back come in again once one of the answers they
        gave way to has gone, and after all that paused."""
        limit, here = self.memory_limit, set(gen._generation_batch.uids)
        if len(here) + len(gen._prompt_batch) + len(gen._parked) != 1:
            limit.is_last = False
        if not here:
            limit.nobody_decodes()
        if not here or not self._held_for <= here:
            self._held_for = set()
        gen.holds_prompts = bool(
            self._held_for or self._paused or self._returned or limit.is_last
        )

    def _read_again_next(self, gen: BatchGenerator, uid: int) -> None:
        """`_read_again`, and it is the next to come in, where nothing went wrong
        with it."""
        waiting = gen._unprocessed_sequences
        before = len(waiting)
        self._read_again(gen, uid)
        waiting.rotate(len(waiting) - before)

    def _read_again(self, gen: BatchGenerator, uid: int) -> None:
        """A prompt goes back to the queue, without the cache it was read into.
        All the while it counts as waiting: nobody is admitted in its place. An
        answer that had just come back waits on, still the first, and not only until
        the next round: one of the others has to end."""
        if (paused := self._returned.pop(uid, None)) is not None:
            self._take_out(gen, uid)
            gen.returning.discard(uid)
            paused.uid = uid
            self._paused.appendleft(paused)
            self._held_for = set(gen._generation_batch.uids)
            return
        with self._lock:
            stream = self._admitting = self._live.pop(uid, None)
        self._take_out(gen, uid)
        if stream is not None:
            self._admit(gen, stream)
            self._admitting = None

    def _take_out(self, gen: BatchGenerator, uid: int) -> None:
        """A prompt and what is kept for it leave the generator."""
        gen.remove([uid])
        self._let_go_of_rows(gen)
        for kept in (self._bookkeeping, self._stride, self._budgets, self._observed):
            kept.pop(uid, None)
        self._forget_row(uid)

    def _begin(self, uid: int, tokens: list[int], snapshot, covered: int = 0) -> None:
        spec = self.speculator
        kw = {"tokens": tokens} if spec.begin_takes_tokens else {}
        if spec.begin_takes_covered:
            kw["covered"] = covered
        idle = self._never_drafts(uid)
        # A history for a row that never drafts is memory and head calls spent.
        # Of an answer that paused the prompt alone: its history goes on as it was.
        stream = self._live.get(uid)
        prompt = tokens if stream is None else stream.request.tokens
        spec.proposer.begin(uid, len(prompt), None if idle else snapshot, **kw)
        sit_out = getattr(spec.proposer, "sit_out", None)
        if idle and sit_out is not None:
            sit_out(uid)

    def _forget_row(self, uid: int) -> None:
        self._spec_coupling.pop(uid, None)
        self._spans.pop(uid, None)
        self._positions.pop(uid, None)
        if self.speculator is not None:
            self.speculator.proposer.drop(uid)
            self.speculator.fast_from.pop(uid, None)

    def _warmup(self, gen: BatchGenerator) -> None:
        cache = make_request_cache(self.model, self.kv_policy)
        if self._persist is not None:
            classes = persist.unsupported(for_store(cache))
            if classes:
                # The store would hold the option in name only.
                raise ValueError(
                    f"prompt cache: the store on disk does not carry the cache "
                    f"classes of this model ({', '.join(classes)}); leave "
                    "--prompt-cache-dir unset"
                )
        # Nobody makes room for a call of the warm-up that the valve would hold back, and
        # it is cold: its time is no pace.
        gen.prefill_valve = gen.prefill_pace = None
        valve, limit = self.prefill_valve, self.memory_limit
        tokens = list(self.warmup_tokens)
        if limit is not None:
            tokens += tokens[:1] * (valve.narrowest + 1 - len(tokens))
        valve.begin_warm_up()
        (uid,) = gen.insert([tokens], max_tokens=[1], caches=[cache])
        while True:
            _, generated = gen.next()
            if any(r.uid == uid and r.finish_reason for r in generated):
                break
            if limit is not None and not gen.row_bytes:
                made, longer = gen.note_row()
                call = valve.end_warm_up(len(tokens) - 1, made)
                # A longer cache is held, and lies there once more while it is copied.
                limit.note_short_request(call + 2 * longer)
        if limit is None:
            valve.end_warm_up(len(tokens))
        self._forget_row(uid)
        self._applied_caches = describe_caches(cache)
        self._kv_notice = kept_notice(self.model, self.kv_policy)
        if self._kv_notice:
            logger.warning("kv: %s", self._kv_notice)
        if self.speculator is not None or self.image_capabilities["position_ids"]:
            # The trunk's head must give the model's own logits: a family
            # whose post-processing it does not compose is refused here.
            # A positioned family decodes under the same batch class even
            # without a proposer (its rows carry the rope delta).
            check_head(self.model, list(self.warmup_tokens))
        if self.speculator is not None:
            # A verify cycle per kind of drafter at the configured KV layout, so a
            # head or cache layer the path cannot carry fails at start, not later.
            spec = self.speculator
            if spec.regulator.applies_to is not None:
                self._warmup_cycle(gen, copies=False)
            if spec.free:
                self._warmup_cycle(gen, copies=True)
            drafted_by = spec.proposer.describe().get("drafted_by", {})
            idle = [kind for kind, n in drafted_by.items() if not n]
            if idle:
                raise RuntimeError(
                    f"the speculative warm-up ran no {', '.join(idle)} draft"
                )
            probe = (list(self.warmup_tokens), spec.max_width + 1)
            spec.checked_width = spec.max_width
            if spec.mode == "kernels":
                # Nothing of the kernels is measured here; the tests hold
                # them to plain decoding.
                spec.exact = {
                    "path": "kernels",
                    "installed": exact.counts(self.model),
                }
            else:
                spec.exact = width_check(self.model, self.kv_policy, *probe)
                spec.exact["rows"] = {1: dict(spec.exact)}
            if spec.mode != "positions":
                # The warm-up's copies all hold: a rejected draft is taken
                # back here under the mode that serves, whatever was drafted.
                rollback_check(
                    self.model, self.kv_policy, *probe, exact=spec.mode == "kernels"
                )
            if gen.completion_batch_size >= 2:
                self._warmup_two_rows(gen, probe)
            elif spec.mode != "kernels":
                self._exact_reason(
                    "the batch holds one row (decode and prompt concurrency are 1)"
                )
            # The warm-up's measurements are cold (first shapes, a prompt of
            # a few tokens): the regulator starts over from its priors.
            spec.regulator.reset()
            logger.info(
                "speculative: exact_verify %s runs the %s verify",
                spec.exact_verify,
                spec.mode,
            )
        gen.prefill_valve, gen.prefill_pace = self.prefill_valve, self.prefill_pace
        gen.last_prefill = None
        self._last_step = time.monotonic()

    def _warmup_cycle(self, gen: BatchGenerator, copies: bool) -> None:
        """One row up to its first verify cycle. `copies`: the target is made
        to write zeros on the prompt of zeros, so a lookup finds its copy
        whatever the weights; else a chain's lookup sits the cycle out and
        the head drafts."""
        spec = self.speculator
        tokens = list(self.warmup_tokens)
        (uid,) = gen.insert(
            [tokens],
            # Room for the plain steps a new width takes first and a cycle
            # as wide as the widest draft (how much is a placeholder).
            max_tokens=[spec.max_width + 1 + PLAIN_STEPS],
            caches=[make_request_cache(self.model, self.kv_policy)],
            logits_processors=[[_force_zero]] if copies else None,
        )
        self._spec_coupling[uid] = None
        self._begin(uid, tokens, None)
        alone = not copies and spec.isolates
        if alone:
            spec.proposer.regulated_only = True
        cycles = spec.cycles
        live = True
        try:
            while live and spec.cycles == cycles:
                _, generated = gen.next()
                live = not any(r.uid == uid and r.finish_reason for r in generated)
        finally:
            if alone:
                spec.proposer.regulated_only = False
        if live:
            gen.remove([uid])
        self._forget_row(uid)
        if spec.cycles == cycles:
            raise RuntimeError(
                "the speculative warm-up ran no verify cycle; the proposer "
                "drafted nothing"
            )

    def _install_kernels(self) -> None:
        """The exact kernels in place of the model's projections, for a model
        they cover; before anything runs on it."""
        gap = exact.coverage_gap(self.model)
        if gap is not None:
            raise RuntimeError(f"the exact kernels do not cover this model: {gap}")
        exact.claim(self.model)
        self._exact_swapped = exact.install(self.model)

    def _exact_reason(self, reason: str) -> None:
        report = self.speculator.exact
        report["reason"] = "; ".join(filter(None, [report.get("reason"), reason]))

    def _warmup_two_rows(self, gen: BatchGenerator, probe: tuple) -> None:
        """The width check of the block verify and one verify cycle at two
        rows: /health carries the evidence for a batch, and the first
        measured cycle of a batch does not pay for the block's first
        shapes."""
        spec = self.speculator
        spec.exact["rows"][2] = width_check(self.model, self.kv_policy, *probe, rows=2)
        held_back = spec.held_back(2)
        if held_back is not None:
            self._exact_reason(f"{held_back}; a batch decodes plainly")
            return
        rollback_check(self.model, self.kv_policy, *probe, rows=2)
        # Both rows prefill in one call, whatever the prompt concurrency, so
        # they meet at the first step.
        prefill_batch_size = gen.prefill_batch_size
        gen.prefill_batch_size = max(prefill_batch_size, 2)
        try:
            # Room for the plain steps a new width takes first and a cycle
            # after them (how much is a placeholder).
            uids = gen.insert(
                [list(self.warmup_tokens)] * 2,
                max_tokens=[16 * (spec.max_width + 2)] * 2,
                caches=[
                    make_request_cache(self.model, self.kv_policy) for _ in range(2)
                ],
                logits_processors=[[_force_zero]] * 2 if spec.free else None,
            )
            for uid in uids:
                self._spec_coupling[uid] = None
                self._begin(uid, list(self.warmup_tokens), None)
            live = set(uids)
            while live and not spec.by_width.get(2, {}).get("cycles"):
                _, generated = gen.next()
                live -= {r.uid for r in generated if r.finish_reason}
            gen.remove(list(live))
        finally:
            gen.prefill_batch_size = prefill_batch_size
        for uid in uids:
            self._forget_row(uid)
        if not spec.by_width.get(2, {}).get("cycles"):
            raise RuntimeError(
                "the speculative warm-up ran no verify cycle at two rows; the "
                "proposer drafted nothing"
            )

    def _loop(self) -> None:
        batch_class = (
            SpeculativeGenerationBatch.bound(
                self.speculator, lambda uid: self._positions.get(uid, (None, 0))[1]
            )
            if self.speculator is not None or self.image_capabilities["position_ids"]
            else None
        )
        if self._ahead is not None:
            batch_class = type(
                "LateRowsBatch",
                (batch_class or GenerationBatch,),
                {"late_rows": self._ahead},
            )
        gen = None
        lock_fd = None
        clean = False
        try:
            if self.speculator is not None and self.speculator.mode == "kernels":
                # Before the generator: it builds its first batch at once.
                self._install_kernels()
            gen = BatchGenerator(
                self.model,
                stop_tokens=[],
                generation_batch=batch_class,
                on_step=self._on_step,
                prompt_batch=self._prompt_batch_class(),
                prefill_valve=self.prefill_valve,
                prefill_scope=None if self._ahead is None else self._ahead.prefill,
                start_of=self._start_of,
                **self._gen_args,
            )
            self._gen = gen
            if self.memory_limit is not None:
                self.memory_limit.model_is_loaded(warms_up=True)
                gen.decode_gate = self.memory_limit
            try:
                self._warmup(gen)
            finally:
                # Its checks compare what forwards compute. When one had no rows, that
                # is the reason, not what the check says.
                self._check_rows()
            if self.memory_limit is not None:
                self.memory_limit.model_is_loaded()
            if self._stop.is_set():
                return  # the caller stopped waiting for the start
            if self._persist is not None:
                lock_fd = self._lock_namespace()
            with self._lock:
                # The caller may have stopped waiting during the lock wait.
                if self._stop.is_set():
                    return
                self._ready.set()
            if self._persist is not None:
                self._load_persistent()
                self._persist_loaded = True
            while not self._stop.is_set():
                # Admit what is waiting; block only when there is nothing to do.
                stream = self._next_request(0 if self._live else 0.1)
                while stream is not None:
                    if stream.cancelled:
                        stream.put(None)
                    else:
                        self._admit(gen, stream)
                    stream = self._next_request(0)

                self._drop_cancelled(gen)
                if self.memory_limit is not None:
                    held = gen.prompt_cache_nbytes + self.prefix_store.nbytes
                    self.memory_limit.note_requests(held)
                if not self._live:
                    if self.memory_limit is not None:
                        self._let_prompts_in(gen)
                        self._settle_stage(is_idle=True)
                    continue

                if self.memory_limit is not None:
                    self.memory_limit.hold()
                    self._let_prompts_in(gen)
                    self._bring_back(gen)
                prompt_responses, gen_responses = gen.next()
                self._last_step = time.monotonic()
                if gen.stall_streak:
                    self._relieve_stall(gen)

                for r in prompt_responses:
                    s = self._live.get(r.uid)
                    if s is None:
                        continue
                    s.put(PromptProgress(r.progress[0], r.progress[1], s.prompt_cached))
                    # The generator splits the last prompt token into its own
                    # segment. The end before it is the prompt's checkpoint:
                    # a lookup keeps one token to prefill, so the same prompt
                    # again resumes from len-1; a snapshot after the last
                    # token would serve only longer prompts.
                    covered = self._bookkeeping[r.uid][0]
                    if r.end_of_segment and not r.end_of_prompt:
                        self._checkpoint(gen, r.uid, covered + r.progress[0])
                    elif not r.end_of_prompt:
                        self._stride_checkpoint(gen, r.uid, covered + r.progress[0])
                    else:
                        self._goes_on(gen, r.uid)

                ended = [r.prompt_cache for r in gen_responses if r.finish_reason]
                if ended:
                    gen.settle(ended)
                    ended = None
                for r in gen_responses:
                    s = self._live.get(r.uid)
                    if s is None:
                        continue
                    if r.finish_reason is not None:
                        # Store first: when the caller sees the last token,
                        # the next request can already find the entry. A
                        # store that fails costs that entry, not the engine:
                        # the token still goes out, health counts the loss.
                        self._check_rows()
                        _, checkpoints, origin = self._bookkeeping.pop(
                            r.uid, (0, {}, None)
                        )
                        self._stride.pop(r.uid, None)
                        try:
                            self._store_finished(s, r, checkpoints, origin)
                        except Exception:  # noqa: BLE001 - logged and counted
                            self.store_failures += 1
                            logger.exception(
                                "storing request %s failed; the answer is delivered, "
                                "the entry is not kept",
                                s.request.request_id,
                            )
                    self._deliver(s, r)
                    if r.finish_reason is not None:
                        with self._lock:
                            del self._live[r.uid]
                        self._budgets.pop(r.uid, None)
                        self._observed.pop(r.uid, None)
                        self._forget_row(r.uid)
                # The cache of a finished row would outlive its store entry, and
                # stay where the store keeps none.
                gen_responses = r = checkpoints = None
                if self.memory_limit is not None:
                    self._keep_the_limit(gen)
            clean = True
        finally:
            # While the folder is ours, and before what is saved needs their room.
            for paused in (*self._paused, *self._returned.values()):
                paused.forget_file()
            try:
                # A worker that died writes nothing; a stop before the
                # folder was read would publish an empty store over it.
                if clean and self._persist_loaded:
                    self._save_persistent()
            finally:
                if gen is not None:
                    self._counted = self._count(gen)
                    gen.close()
                if self.memory_limit is not None:
                    self.memory_limit.release()
                self._gen = None
                if lock_fd is not None:
                    # The lock is the worker's: freed after the save, so the
                    # namespace can be taken again in this process.
                    persist.unlock_namespace(lock_fd)

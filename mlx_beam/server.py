"""The HTTP server: routes, JSON in and out, server-sent events for streams.

Standard library only, one thread per connection; every request ends up as
a token request on the engine's single worker.
"""

from __future__ import annotations

import hashlib
import json
import logging
import mmap
import queue
import re
import select
import signal
import socket
import sys
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from socketserver import TCPServer
from typing import Any

from mlx_beam import __version__
from mlx_beam.api import (
    chat,
    compatibility,
    completions,
    messages,
    metrics,
    repair,
    responses,
    roles,
    turns,
)
from mlx_beam.api.access import Access, check_allowed_origins
from mlx_beam.api.defaults import RequestDefaults
from mlx_beam.api.errors import (
    MAX_NESTING,
    ApiError,
    no_vision,
    shortened,
    unreadable,
)
from mlx_beam.api.fields import (
    CHAT,
    COMPLETIONS,
    MESSAGES,
    RESPONSES,
    IgnoredFields,
    Table,
)
from mlx_beam.api.reasoning import (
    can_think,
    default_budget,
    effort_capability,
    read_server_args,
    renderer_reasoning_keys,
)
from mlx_beam.api.room import Room
from mlx_beam.api.tool_support import takes_tools
from mlx_beam.engine import (
    ContextTooLong,
    Engine,
    EngineDead,
    GenerationRequest,
    InvalidRequest,
    QueueFull,
    reset_peak_memory,
)
from mlx_beam.renderer import prompt_format

logger = logging.getLogger(__name__)

MAX_BODY_BYTES = 64 << 20
# What bodies have together until their prompts are built (placeholder). 256 MiB of them
# take 521 MiB of memory (2026-12-25, M5 Ultra).
MAX_BODIES_BYTES = 1 << 30
# Smaller bodies count only when they have images, so no text is refused for the images
# of others: a million tokens of text have about as many bytes (placeholder).
SMALL_BODY_BYTES = 4 << 20
# So much of a body lies in the heap, which takes blocks of this size again for the next
# one (2 MiB, and not 4: 2027-01-01, M5 Ultra, macOS 27.2). A body with more goes on in
# pages of its own.
HEAP_BODY_BYTES = 2 << 20
# Bytes a second that a body comes with at least, beside SOCKET_TIMEOUT_S for all of it
# (placeholder: a slow line still brings its images, and one that drips does not last).
MIN_BODY_RATE = 32 << 10
# The most that is read of a body before it is counted (placeholder).
BODY_CHUNK_BYTES = 1 << 20
# The tokens that the images of all requests take between the vision tower and the
# end of their prompts, where the model names no context (placeholder).
MAX_IMAGE_TOKENS = 1 << 20
# Seconds of silence on a stream before a keepalive goes out: while the prompt
# waits or prefills, and while a tool call is decoded without a chunk. Half of the
# shortest limit a client has: Claude Code can be set to end a silent stream after
# 10 s, and held with 5 s (measured 2026-12-24, M5 Ultra, Claude Code 2.1.355).
KEEPALIVE_S = 5.0
# A socket that neither delivers the body nor takes the stream for this long
# is given up: the request is cancelled instead of holding a batch slot.
SOCKET_TIMEOUT_S = 30.0
# How often a response that is not streamed looks whether its client is
# still there: a peek at the socket, cheap, once a second.
DISCONNECT_CHECK_S = 1.0
# Tokens ready at once go out in one write; a slow socket blocks once per
# batch of chunks instead of once per token.
SSE_WRITE_BATCH_BYTES = 64 << 10


# An HTTP token (RFC 9110 5.6.2): the only shape a header name has.
_HEADER_NAME = re.compile(r"[A-Za-z0-9!#$%&'*+.^_`|~-]+")
_CONTROL = re.compile(r"[\x00-\x1f\x7f-\x9f]")


class Served:
    """What the handler threads share: the engine, the tokenizer, the name."""

    def __init__(
        self,
        engine: Engine,
        tokenizer,
        model_name: str,
        reasoning_field: str = "reasoning",
        defaults: RequestDefaults | None = None,
        allowed_origins: Sequence[str] = (),
        access: Access | None = None,
        chat_template_source: str = "model",
        frontend=None,
        vision_refused: str | None = None,
        package: dict | None = None,
    ):
        if reasoning_field not in chat.REASONING_FIELDS:
            raise ValueError(f"unknown reasoning field {reasoning_field!r}")
        self.engine = engine
        self.tokenizer = tokenizer
        self.model_name = model_name
        self.reasoning_field = reasoning_field
        self.defaults = defaults or RequestDefaults()
        self.allowed_origins = check_allowed_origins(allowed_origins)
        # Who may call: the key policy and the Host names, from the bind.
        self.access = access or Access.local()
        # "model", "flag" or "default": where the chat template came from;
        # the renderer's name when it has no template (mistral-common, qwen4),
        # for the engine's own format read from the loaded tokenizer.
        rendering = prompt_format(tokenizer)
        if rendering.is_built_in:
            chat_template_source = rendering.name
        self.chat_template_source = chat_template_source
        # The modality frontend a separate package loaded for this
        # checkpoint (mlx-beam-vision), or None: text only.
        self.frontend = frontend
        # Why a provider that claimed this checkpoint was not taken (its
        # needs the text model does not meet); health carries it.
        self.vision_refused = vision_refused
        self.ignored_fields = IgnoredFields()
        self.adjustments = compatibility.Adjustments(self.defaults.compatibility_mode)
        # Measured before the first request, which would wait for it.
        args = read_server_args(self.defaults.chat_template_args)
        roles.measure_system_places(tokenizer, args)
        turns.describe(tokenizer)
        self.bodies = Room("bytes of bodies", MAX_BODIES_BYTES)
        # As many as one prompt can have: a request alone never waits.
        most = chat.lowest(engine.max_context, engine.max_prompt_tokens)
        self.image_tokens = Room("tokens of images", most or MAX_IMAGE_TOKENS)
        # The package layout of the checkpoint and what of it is not in use;
        # None for a plain checkpoint.
        self.package = package
        # Found before the first request, which would wait for it.
        self._control_tokens()
        self.started_at = time.time()
        # OpenAI's system_fingerprint: the same value for every answer this
        # set-up gives - model, package version and KV layout hashed.
        layout = json.dumps(
            engine.health().get("kv", {}).get("applied"), sort_keys=True
        )
        digest = hashlib.sha256(f"{model_name}|{__version__}|{layout}".encode())
        self.fingerprint = "fp_" + digest.hexdigest()[:12]

    def origin_allowed(self, origin: str | None) -> bool:
        """Whether a request with this Origin header may run: no header is
        no browser (CLI, SDK, curl, a proxy that drops it), `*` admits every
        page, otherwise the value must equal a listed origin, as in CORS."""
        if origin is None or "*" in self.allowed_origins:
            return True
        return origin in self.allowed_origins

    def _control_tokens(self) -> dict | None:
        """None without a chat template."""
        if not getattr(self.tokenizer, "has_chat_template", False):
            return None
        client_text = getattr(self.tokenizer, "client_text", None)
        return None if client_text is None else client_text.described

    def capabilities(self) -> dict:
        t = self.tokenizer
        return {
            "chat": bool(getattr(t, "has_chat_template", True)),
            "tools": takes_tools(t),
            "thinking": bool(getattr(t, "has_thinking", False)),
            # What the template does with reasoning_effort, measured at
            # load: the kwarg it reads, whether it checks the word, the set.
            "effort": effort_capability(t).describe(),
            "vision": self.frontend is not None,
            "audio": False,
        }

    def reasoning_markers(self) -> dict:
        """The think family and its markers as the tokenizer found them:
        the evidence behind capabilities.thinking."""
        t = self.tokenizer
        markers = t.think_markers
        if not markers.start:
            return {"family": None}
        # A vocabulary can have the markers of a model that never thinks.
        thinks = getattr(t, "has_thinking", False)
        close = with_tools = list(chat.forced_close(t)) if thinks else []
        if markers.close_before_recipient:
            with_tools = list(chat.reasoning_limits(t, [], None, tools=True).close)
        return {
            "family": markers.name,
            # How a request switches the block off: the template's kwarg, or
            # not at all (then capabilities.thinking is false unless the
            # template or the family opens it).
            "switch": getattr(t, "thinking_switch", None),
            # What a request gets that says nothing about it.
            "default": chat.thinking_default(t, self.defaults),
            "start": markers.start,
            "end": markers.end,
            "openers": list(markers.openers),
            "label_end": markers.label_end,
            "close_tokens": close,
            "close_tokens_with_tools": with_tools,
        }

    def tool_markers(self) -> dict:
        t = self.tokenizer
        if not getattr(t, "has_tool_calling", False):
            return {"parser": None}
        return {
            "parser": getattr(t, "tool_parser_type", None),
            "start": getattr(t, "tool_call_start", None),
            "end": getattr(t, "tool_call_end", None),
            "via_label": t.think_markers.calls_via_label,
            # As the template's own call showed it at the load, or as a built-in
            # format has it; None: the format marks the ends of a value otherwise.
            "values_on_lines": getattr(t, "tool_values_on_lines", None),
            # The repair ladder's counters since start: calls read as they
            # were, after the JSON was mended, after values were coerced, calls
            # that fit no tool or not its schema (sent as they are), and what
            # could not be read or sent (returned as text).
            "repairs": dict(repair.STATS),
        }

    def models(self) -> dict:
        caps = self.capabilities()
        modalities = ["text"]
        if caps["vision"]:
            modalities.append("image")
        if caps["audio"]:
            modalities.append("audio")
        return {
            "object": "list",
            "data": [
                {
                    "id": self.model_name,
                    "object": "model",
                    "created": int(self.started_at),
                    "owned_by": "mlx-beam",
                    # The context the engine serves (prompt plus generated),
                    # under both names clients read, and the completion
                    # default a request may override.
                    "context_length": self.engine.max_context,
                    "max_model_len": self.engine.max_context,
                    "max_completion_tokens": chat.lowest(
                        self.defaults.max_completion_tokens, self.engine.max_context
                    ),
                    "input_modalities": modalities,
                    "capabilities": caps,
                }
            ],
        }

    def request_defaults(self) -> dict:
        """Each default with its source; the reasoning budget as it holds, also
        when it stands among the template arguments."""
        told = self.defaults.describe()
        budget = default_budget(self.tokenizer, self.defaults)
        if budget != self.defaults.max_reasoning_tokens:
            source = told["chat_template_args"]["source"]
            told["max_reasoning_tokens"] = {"value": budget, "source": source}
        return told

    def health(self) -> dict:
        h = self.engine.health()
        h["model"] = self.model_name
        h["package"] = self.package
        h["capabilities"] = self.capabilities()
        h["reasoning"] = self.reasoning_markers()
        h["reasoning"]["effort"] = effort_capability(self.tokenizer).describe()
        if can_think(self.tokenizer):
            told = chat.thinking_default(self.tokenizer, self.defaults)
            h["reasoning"].setdefault("default", told)
        h["tools"] = self.tool_markers()
        # What serves images, with its evidence, or why nothing does; None: the
        # caller did not say.
        if self.frontend is not None:
            h["vision"] = self.frontend.describe()
        elif self.vision_refused:
            h["vision"] = {"refused": self.vision_refused}
        else:
            h["vision"] = None
        # Which streaming detokenizer the loader picked, as evidence that a
        # tekken checkpoint decodes from its own bytes; None for a stub.
        detokenizer = getattr(self.tokenizer, "_detokenizer", None)
        # How the template takes the roles the formats admit, measured
        # once: `developer` native or rendered as system.
        h["template"] = {
            "source": self.chat_template_source,
            "roles": roles.describe(self.tokenizer),
            # Where text in front of a call goes when the turn comes back.
            "text_before_a_call": turns.describe(self.tokenizer),
            "earlier_reasoning": turns.describe_reasoning(self.tokenizer),
            # Whether it is the checkpoint's own word for word.
            "edits": turns.describe_edits(self.tokenizer),
            # How the name of a control token in a text of a request stays text.
            "control_tokens": self._control_tokens(),
            "detokenizer": None if detokenizer is None else type(detokenizer).__name__,
        }
        maker_prompt = getattr(self.tokenizer, "maker_prompt", None)
        if maker_prompt is not None:
            # What a chat without a system prompt gets; None when it gets none.
            h["template"]["default_system_prompt"] = maker_prompt.source
        if prompt_format(self.tokenizer).is_built_in:
            # The file the vocabulary was read from: tiktoken.model or tokenizer.json.
            h["template"]["vocabulary"] = self.tokenizer.vocabulary_source
        h["api"] = {
            "reasoning_field": self.reasoning_field,
            "compatibility": self.adjustments.describe(),
            "defaults": self.request_defaults(),
            "allowed_origins": list(self.allowed_origins),
            "auth": self.access.describe(),
            "chat_template": self.chat_template_source,
            # Which message keys the template reads earlier reasoning from.
            "reasoning_keys_read": list(renderer_reasoning_keys(self.tokenizer)),
        }
        # What requests take that the engine has not read yet.
        h["room"] = {
            "bodies": self.bodies.describe(),
            "image_tokens": self.image_tokens.describe(),
        }
        h["version"] = __version__
        return h


def _in_pages(begun: bytearray, length: int) -> mmap.mmap:
    """Pages for a body of `length` bytes that has `begun`. The system has them back
    once they are closed, or nobody holds them."""
    try:
        pages = mmap.mmap(-1, length, flags=mmap.MAP_PRIVATE)
    except OSError as e:
        raise MemoryError(f"no memory for a body of {length} bytes: {e}") from e
    pages.write(begun)
    return pages


def _text_of(pages: mmap.mmap, length: int) -> str:
    """The text of the JSON in the first `length` bytes of `pages`, which are closed."""
    with pages, memoryview(pages)[:length] as body:
        return str(body, json.detect_encoding(bytes(body[:4])), "surrogatepass")


class Handler(BaseHTTPRequestHandler):
    served: Served  # set by make_handler
    server_version = f"mlx-beam/{__version__}"
    timeout = SOCKET_TIMEOUT_S
    _streaming = False
    _sse_events = False
    _pending = b""
    _last_write = 0.0

    def log_message(self, fmt, *args):  # one line per request, via logging
        line = shortened(fmt % args)
        # A control character in the path could rewrite the lines of a terminal.
        line = _CONTROL.sub(lambda char: f"\\x{ord(char[0]):02x}", line)
        logger.info("%s %s", self.address_string(), line)

    def send_error(self, code, message=None, explain=None):
        # The standard library's own refusals quote the request line.
        super().send_error(code, message and shortened(message), explain)

    # -- plumbing ---------------------------------------------------------

    def _send_json(
        self, status: int, payload: dict, extra_headers: dict | None = None
    ) -> None:
        self._send_bytes(
            status, json.dumps(payload).encode(), "application/json", extra_headers
        )

    def _send_text(self, status: int, text: str, content_type: str) -> None:
        self._send_bytes(status, text.encode(), content_type)

    def _send_bytes(
        self,
        status: int,
        body: bytes,
        content_type: str,
        extra_headers: dict | None = None,
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        for key, value in (extra_headers or {}).items():
            self.send_header(key, value)
        if status >= 400:
            # Nothing more is coming on a failed request.
            self.send_header("Connection", "close")
            self.close_connection = True
        self._cors()
        self.end_headers()
        self.wfile.write(body)

    def _error_body(self, err: ApiError) -> dict:
        # The messages endpoints answer in Anthropic's envelope.
        if self.path.startswith("/v1/messages"):
            return messages.anthropic_error(err)
        return err.body()

    def _send_error(self, err: ApiError) -> None:
        # A full queue clears; a dead engine does not come back on its own.
        headers = {"Retry-After": "1"} if err.code == "queue_full" else None
        self._send_json(err.status, self._error_body(err), headers)

    def _cors(self) -> None:
        allowed = self.served.allowed_origins
        if "*" in allowed:
            origin = "*"
        else:
            # Answer with the configured origin the caller's one equals -
            # the configuration's string, not the request's, goes out.
            self.send_header("Vary", "Origin")
            asked_origin = self.headers.get("Origin")
            origin = next((o for o in allowed if o == asked_origin), None)
            if origin is None:
                return
        self.send_header("Access-Control-Allow-Origin", origin)
        self.send_header("Access-Control-Expose-Headers", compatibility.HEADER)
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        # A browser client sends its own header names (the OpenAI SDK adds
        # x-stainless-*); the preflight must allow what it asked for. Only
        # header names go back out: http.server writes header values as
        # they are, so a folded request line must not reach the response.
        asked = self.headers.get("Access-Control-Request-Headers") or ""
        names = [n.strip() for n in asked.split(",")]
        allowed_headers = ", ".join(n for n in names if _HEADER_NAME.fullmatch(n))
        self.send_header(
            "Access-Control-Allow-Headers",
            allowed_headers or "Content-Type, Authorization",
        )
        self.send_header("Access-Control-Max-Age", "600")

    def _start_sse(self, extra_headers: dict | None = None) -> None:
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        for key, value in (extra_headers or {}).items():
            self.send_header(key, value)
        self._cors()
        self.end_headers()

    def _sse_bytes(self, payload: Any, event: str | None = None) -> bytes:
        data = payload if isinstance(payload, str) else json.dumps(payload)
        head = f"event: {event}\n" if event else ""
        return f"{head}data: {data}\n\n".encode()

    def _sse(self, payload: Any, event: str | None = None) -> None:
        self.wfile.write(self._sse_bytes(payload, event))
        self.wfile.flush()

    def _read_json(self) -> dict:
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            raise ApiError("Content-Length must be a number") from None
        if length < 0:
            raise ApiError("Content-Length must not be negative")
        if length > MAX_BODY_BYTES:
            raise ApiError("request body too large", status=413)
        if not length and "chunked" in (self.headers.get("Transfer-Encoding") or ""):
            raise ApiError("chunked request bodies are not supported", status=411)
        raw = self._read_body(length)
        try:
            if isinstance(raw, bytearray):
                body = json.loads(raw or b"{}")
            else:
                # As `json.loads` reads bytes, without a copy of them in the heap.
                body = json.JSONDecoder().decode(_text_of(raw, self._length))
        except UnicodeDecodeError as e:
            raise ApiError(f"request body is not UTF-8: {e.reason}") from None
        except json.JSONDecodeError as e:
            raise ApiError(f"invalid JSON: {e.msg}") from None
        except RecursionError:
            raise ApiError(
                f"the request body is nested deeper than {MAX_NESTING} levels"
            ) from None
        except ValueError:
            raise ApiError(
                "the request body holds an integer of more than "
                f"{sys.get_int_max_str_digits()} digits"
            ) from None
        reason = unreadable(body)
        if reason:
            fields = body.items() if isinstance(body, dict) else ()
            field = next((name for name, value in fields if unreadable(value)), None)
            raise ApiError(f"{field or 'the request body'} {reason}", param=field)
        return body

    def _read_body(self, length: int) -> bytearray | mmap.mmap:
        """The body, counted as it comes in: a length that is only announced takes
        nothing. Without room it is read to its end and let go, since a client that
        still sends would not get to see the error."""
        begun, raw, came = time.monotonic(), bytearray(), 0
        refused: QueueFull | MemoryError | None = None
        while came < length:
            chunk = self.rfile.read1(min(length - came, BODY_CHUNK_BYTES))
            if not chunk:
                break
            came += len(chunk)
            took = time.monotonic() - begun
            if took > SOCKET_TIMEOUT_S + came / MIN_BODY_RATE:
                raise TimeoutError(f"{came} of {length} bytes in {took:.0f} s")
            if refused:
                continue
            if isinstance(raw, bytearray):
                raw += chunk
            else:
                raw.write(chunk)
            try:
                if came > SMALL_BODY_BYTES:
                    self._count_body(came)
                if came > HEAP_BODY_BYTES and isinstance(raw, bytearray):
                    raw = _in_pages(raw, length)
            except (QueueFull, MemoryError) as e:
                refused, raw = e, bytearray()
                self._give_back(self.served.bodies)
        if refused:
            raise refused
        self._length = came
        return raw

    def _count_body(self, n: int) -> None:
        """Takes room for `n` bytes of this request in all."""
        room = self.served.bodies
        taken = self._taken.get(room, 0)
        if n > taken:
            if not room.take(n - taken):
                raise QueueFull(
                    "the bodies of requests that wait take all the memory that there "
                    "is for them"
                )
            self._taken[room] = n

    # -- admission --------------------------------------------------------

    def _admitted(self) -> bool:
        """The Host must be one the server was told about (a browser's DNS
        rebinding sends another), an Origin, when a browser sends one, must
        be on the list, and outside loopback the key must match; a preflight
        carries no credentials by the browser's rules and is let through to
        its CORS answer."""
        access = self.served.access
        if not access.host_allowed(self.headers.get("Host")):
            self._send_error(
                ApiError(
                    "the Host header is not one this server answers to; "
                    "start it with --allowed-hosts to add it",
                    status=403,
                    type="permission_error",
                    code="host_not_allowed",
                )
            )
            return False
        # Before the key: the preflight skips the key and would pass unchecked.
        origin = self.headers.get("Origin")
        if not self.served.origin_allowed(origin):
            if origin == "null":
                message = (
                    "the Origin header is null (a page opened from a file or in "
                    "a sandboxed frame), which no --allowed-origins entry can "
                    "name; only '*' admits it, and '*' admits every page"
                )
            else:
                message = (
                    "the Origin header names a page this server does not answer "
                    "to; start it with --allowed-origins to add it"
                )
            self._send_error(
                ApiError(
                    message,
                    status=403,
                    type="permission_error",
                    code="origin_not_allowed",
                )
            )
            return False
        if self.command != "OPTIONS" and not access.authorized(self.headers):
            self._send_json(
                401,
                self._error_body(
                    ApiError(
                        "a valid API key is required: Authorization: Bearer "
                        "<key> or x-api-key",
                        status=401,
                        type="invalid_request_error",
                        code="invalid_api_key",
                    )
                ),
                {"WWW-Authenticate": "Bearer"},
            )
            return False
        return True

    # -- routes -----------------------------------------------------------

    def do_HEAD(self):
        if not self._admitted():
            return
        self._send_error(
            ApiError(
                "method not allowed",
                status=405,
                type="invalid_request_error",
                code="method_not_allowed",
            )
        )

    do_PUT = do_DELETE = do_PATCH = do_HEAD

    def do_OPTIONS(self):
        if not self._admitted():
            return
        self.send_response(HTTPStatus.NO_CONTENT)
        self._cors()
        self.end_headers()

    def do_GET(self):
        if not self._admitted():
            return
        path = self.path.split("?", 1)[0].rstrip("/")
        if path == "/health":
            h = self.served.health()
            self._send_json(200 if h["alive"] else 503, h)
        elif path == "/v1/models":
            self._send_json(200, self.served.models())
        elif path == "/metrics":
            text = metrics.render(self.served.health(), self.served.model_name)
            self._send_text(200, text, "text/plain; version=0.0.4; charset=utf-8")
        else:
            self._send_error(ApiError("not found", status=404, type="not_found_error"))

    def do_POST(self):
        if not self._admitted():
            return
        path = self.path.split("?", 1)[0].rstrip("/")
        routes: dict[str, Callable[[dict], None]] = {
            "/v1/chat/completions": self._chat,
            "/v1/messages": self._messages,
            "/v1/messages/count_tokens": self._count_tokens,
            "/v1/completions": self._completions,
            "/v1/responses": self._responses,
            "/health/reset-peak": self._reset_peak,
        }
        handler = routes.get(path)
        self._streaming = False
        self._responder = None
        self._taken: dict[Room, int] = {}
        try:
            if handler is None:
                raise ApiError("not found", status=404, type="not_found_error")
            self._body = self._read_json()
            handler(self._body)
        except ApiError as e:
            self._fail(e)
        except (ContextTooLong, InvalidRequest) as e:
            code = "context_length_exceeded" if isinstance(e, ContextTooLong) else None
            self._fail(ApiError(str(e), code=code))
        except EngineDead as e:
            self._fail(
                ApiError(str(e), status=503, type="server_error", code="engine_dead")
            )
        except QueueFull as e:
            self._fail(
                ApiError(str(e), status=503, type="server_error", code="queue_full")
            )
        except (BrokenPipeError, ConnectionResetError):
            logger.info("client went away")
        except TimeoutError as e:
            logger.info("client stalled: %s", e)
            self.close_connection = True
        except OSError as e:
            # The socket itself failed (reset while the body was read, a
            # closed pipe, an aborted connection): nothing can be answered
            # on it, so the connection is closed rather than a 500 written
            # into the fault and raised again from the handler thread.
            logger.info("socket failed: %s", e)
            self.close_connection = True
        except Exception as e:  # noqa: BLE001 - reported, never swallowed
            logger.exception("request failed")
            self._fail(ApiError(repr(e), status=500, type="server_error"))
        finally:
            self._body = {}
            self._give_back(*self._taken)

    def _fail(self, err: ApiError) -> None:
        """An error before the headers is a status; inside a stream it is the
        last event, since the 200 is already on the wire - a responder that
        ends its own stream does so with its events."""
        if not self._streaming:
            self._send_error(err)
            return
        failed = getattr(self._responder, "failed", None)
        if self._sse_events and failed is not None:
            for payload in failed(err):
                self._sse(payload, payload["type"])
            return
        self._sse(self._error_body(err), "error" if self._sse_events else None)
        if not self._sse_events:
            self._sse("[DONE]")

    def _reset_peak(self, _body: dict) -> None:
        # A measurement window: the peak from here on is this phase's peak,
        # not the process's. Answers with the counters before the reset.
        self._send_json(200, {"memory": reset_peak_memory()})

    # -- the three generation endpoints -----------------------------------

    def _run(
        self,
        gen_request,
        responder,
        req,
        sse_events: bool = False,
        headers: dict | None = None,
    ):
        """Submit, then either stream chunks as they come or answer once.

        A plain request waits for the first event before any header goes
        out, so one the worker rejects gets a proper error status; a stream
        opens with the 200 at once and reports a rejection as an error event.
        During a silence the responder's keepalive goes out, so proxies and
        clients do not give the stream up."""
        adjusted = getattr(getattr(req, "chat", req), "adjusted", {})
        headers = {**(headers or {}), **compatibility.header(adjusted)}
        # The prompt is built. What only it needed would stay until the answer is done.
        self._body.clear()
        req.let_go()
        self._give_back(self.served.bodies)
        if not gen_request.spans:
            self._give_back(self.served.image_tokens)
        result = self.served.engine.submit(gen_request)
        self._note_adjusted(adjusted)
        self._sse_events = sse_events
        # Known before the headers go out: a failure after them is its stream's end.
        self._responder = responder
        try:
            if req.stream:
                self._start_sse(headers)
                self._streaming = True
                self._last_write = time.monotonic()
                self._pending = bytearray()
                first = self._await_first(result, keepalive=True)
                if first is None:
                    raise ApiError("the engine produced nothing", status=500)
                events = self._events(first, result)
                try:
                    for payload in responder.stream(events, result.prompt_cached):
                        if responder.assembler.stopped:
                            # Ahead of the end: the client may read it slowly, or
                            # send a next turn that wants the prompt cache at once.
                            result.cancel()
                        self._pending += self._sse_bytes(
                            payload, payload.get("type") if sse_events else None
                        )
                        # Flush when the engine has nothing more ready, or
                        # the batch is large enough as it is.
                        if (
                            not result.ready
                            or len(self._pending) >= SSE_WRITE_BATCH_BYTES
                        ):
                            self._flush_pending()
                    if not sse_events:
                        self._pending += self._sse_bytes("[DONE]")
                except OSError:
                    # The socket is the problem: nothing more goes out.
                    self._pending = bytearray()
                    raise
                finally:
                    # What was generated goes out before any error does.
                    self._flush_pending()
            else:
                first = self._await_first(result, keepalive=False)
                if first is None:
                    raise ApiError("the engine produced nothing", status=500)
                events = self._events(first, result, keepalive=False)
                answer = responder.complete(events, result.prompt_cached)
                result.cancel()  # As above.
                self._send_json(200, answer, headers)
        finally:
            # A text-level stop word or an exception may end the response
            # while the engine is still generating.
            result.cancel()

    def _give_back(self, *rooms: Room) -> None:
        for room in rooms:
            if n := self._taken.pop(room, 0):
                room.give_back(n)

    def _admit(self, request: GenerationRequest, req: chat.ChatRequest) -> None:
        """Ahead of the first image, which waits while others have taken the room."""
        self.served.engine.check(request)
        self._body.clear()
        self._count_body(self._length)
        room, tokens = self.served.image_tokens, req.built.image_tokens
        # What an attempt before this one took: an image had to be left out.
        self._give_back(room)
        room.wait_for(tokens, self._proceed)
        self._taken[room] = tokens

    def _proceed(self) -> None:
        """Raises when the next image of a request would be for nobody."""
        self.served.engine.check_place()
        if self._client_gone():
            raise ConnectionResetError("client went away")

    def _client_gone(self) -> bool:
        try:
            # Not `select`, which takes no descriptor from 1024 on.
            watch = select.poll()
            watch.register(self.connection, select.POLLIN)
            return (
                bool(watch.poll(0)) and self.connection.recv(1, socket.MSG_PEEK) == b""
            )
        except OSError:
            return True

    def _await_first(self, result, keepalive: bool):
        """The first event; while it is awaited a streaming client gets a
        keepalive per wait, but only while the worker keeps stepping - a hung
        worker must not look busy (see _events)."""
        engine = self.served.engine
        self._seen_step = engine.last_step
        while True:
            try:
                first = result.next_event(timeout=KEEPALIVE_S)
                # The prompt is read: from here on the engine counts what it takes.
                self._give_back(self.served.image_tokens)
                return first
            except queue.Empty:
                if self._client_gone():
                    raise ConnectionResetError("client went away") from None
                if keepalive:
                    self._keep_alive_if_working(result)

    def _events(self, first, result, keepalive: bool = True) -> Iterator:
        """The token events, with a keepalive whenever nothing went out
        for KEEPALIVE_S while the worker made progress. A tool call is
        collected until it closes, so a long one is decoded in silence and a
        client's idle timeout would give the request up in the middle of
        it. A worker that stopped stepping gets no keepalive: the silence is
        what lets a watchdog see the hang. Without `keepalive` (a response
        that is not streamed) nothing goes out while waiting, but a client
        that went away is still noticed and the row cancelled - it would
        otherwise decode to max_tokens for nobody."""
        yield first
        if first.finish_reason is not None:
            return
        checked, waited = time.monotonic(), 0.0
        while True:
            timeout = KEEPALIVE_S
            if keepalive:
                if self._pending and not result.ready:
                    # The last tokens gave no event that would have sent it.
                    self._flush_pending()
                # From the last write: a token that gives no event ends no silence.
                silent_since = max(self._last_write, waited)
                timeout = max(0.0, silent_since + KEEPALIVE_S - time.monotonic())
            try:
                event = result.next_event(timeout=timeout)
            except queue.Empty:
                waited = time.monotonic()
                if self._client_gone():
                    raise ConnectionResetError("client went away") from None
                if keepalive:
                    self._keep_alive_if_working(result)
                continue
            if event is None:
                return
            if not keepalive and time.monotonic() - checked >= DISCONNECT_CHECK_S:
                # Nothing is written until the end, so a socket the client
                # closed would not be noticed by a failing write: look.
                checked = time.monotonic()
                if self._client_gone():
                    raise ConnectionResetError("client went away")
            if keepalive and time.monotonic() - self._last_write >= KEEPALIVE_S:
                self._keep_alive(result)
            yield event

    def _keep_alive_if_working(self, result) -> None:
        """A keepalive for a step that the client has no sign of yet, or for an
        event that the responder says is due."""
        step = self.served.engine.last_step
        event_due = getattr(self._responder, "event_due", None)
        if step != self._seen_step or event_due is not None and event_due(step):
            self._keep_alive(result)

    def _keep_alive(self, result) -> None:
        """An event of the request's API, not an SSE comment: SDKs drop
        comments, and clients time what the SDK hands them."""
        if self._pending:
            # What waited behind a tool call or a held prefix comes first, and
            # it is a sign of life itself.
            self._flush_pending()
            return
        self._seen_step = self.served.engine.last_step
        for payload in self._responder.keepalive(result.prompt_cached):
            self._sse(payload, payload["type"] if self._sse_events else None)
        self._last_write = time.monotonic()

    def _flush_pending(self) -> None:
        if self._pending:
            self.wfile.write(self._pending)
            self.wfile.flush()
            self._pending = bytearray()
            # A token without an event does not get here: its step is still unseen.
            self._seen_step = self.served.engine.last_step
        self._last_write = time.monotonic()

    def _check_model(self, body: dict) -> None:
        """A model name that is not the served one is a 404, as at OpenAI;
        a missing name means the served model."""
        name = body.get("model") if isinstance(body, dict) else None
        if name and name != self.served.model_name:
            raise ApiError(
                f"model {name!r} is not served here; loaded: {self.served.model_name!r}",
                status=404,
                type="invalid_request_error",
                param="model",
                code="model_not_found",
            )

    def _log_left_out(
        self, endpoint: str, body: dict, table: Table, req: chat.ChatRequest
    ) -> None:
        """Names what the answer does not take into account."""
        noted = self.served.ignored_fields
        noted.note(endpoint, body, table)
        if req.unread_images:
            why = no_vision(self.served.vision_refused).message
            noted.note_unread_images(endpoint, why)
        noted.note_replaced(endpoint, req.replaced)

    def _chat(self, body: dict) -> None:
        self._check_model(body)
        tok = self.served.tokenizer
        req = chat.parse_chat_request(
            body,
            self.served.model_name,
            self.served.defaults,
            vision=self.served.frontend is not None,
            images_refused=self.served.vision_refused,
        )
        self._log_left_out("/v1/chat/completions", body, CHAT, req)
        gen_request = chat.to_generation_request(
            tok,
            req,
            self.served.defaults,
            self.served.engine.max_context,
            frontend=self.served.frontend,
            max_prompt_tokens=self.served.engine.max_prompt_tokens,
            admit=lambda request: self._admit(request, req),
            proceed=self._proceed,
        )
        responder = chat.ChatResponder(
            tok,
            req,
            gen_request.tokens,
            reasoning_field=self.served.reasoning_field,
            fingerprint=self.served.fingerprint,
        )
        self._run(gen_request, responder, req)

    def _completions(self, body: dict) -> None:
        self._check_model(body)
        tok = self.served.tokenizer
        req = completions.parse_completion_request(
            body, self.served.model_name, self.served.defaults
        )
        if self.served.engine.vocab_size is None and not isinstance(req.prompt, str):
            raise ApiError(
                "prompt must be text: the vocabulary size of this model, which token "
                "ids are checked against, is unknown",
                param="prompt",
            )
        self.served.ignored_fields.note("/v1/completions", body, COMPLETIONS)
        gen_request = completions.to_generation_request(tok, req, self.served.defaults)
        responder = completions.CompletionResponder(
            tok, req, gen_request.tokens, fingerprint=self.served.fingerprint
        )
        self._run(gen_request, responder, req)

    def _messages(self, body: dict) -> None:
        self._check_model(body)
        tok = self.served.tokenizer
        req = messages.parse_messages_request(
            body,
            self.served.model_name,
            self.served.defaults,
            vision=self.served.frontend is not None,
            images_refused=self.served.vision_refused,
        )
        self._log_left_out("/v1/messages", body, MESSAGES, req.chat)
        gen_request = messages.to_generation_request(
            tok,
            req,
            self.served.defaults,
            self.served.engine.max_context,
            frontend=self.served.frontend,
            max_prompt_tokens=self.served.engine.max_prompt_tokens,
            admit=lambda request: self._admit(request, req.chat),
            proceed=self._proceed,
        )
        responder = messages.MessagesResponder(
            tok,
            req,
            gen_request.tokens,
            route_thinking=self.served.reasoning_field != "none",
        )
        self._run(gen_request, responder, req, sse_events=True)

    def _note_adjusted(self, adjusted: dict[str, str]) -> None:
        path = self.path.split("?", 1)[0].rstrip("/")
        self.served.adjustments.note(path, adjusted)

    def _count_tokens(self, body: dict) -> None:
        self._check_model(body)
        req = messages.parse_messages_request(
            body,
            self.served.model_name,
            self.served.defaults,
            vision=self.served.frontend is not None,
            images_refused=self.served.vision_refused,
        )
        self._log_left_out("/v1/messages", body, MESSAGES, req.chat)
        if req.chat.images:
            self._count_body(self._length)
        engine = self.served.engine
        most = chat.lowest(engine.max_context, engine.max_prompt_tokens)
        counted = messages.count_tokens(
            self.served.tokenizer,
            req,
            self.served.frontend,
            most,
            self.served.defaults,
        )
        self._note_adjusted(req.chat.adjusted)
        self._send_json(200, counted, compatibility.header(req.chat.adjusted))

    def _responses(self, body: dict) -> None:
        self._check_model(body)
        tok = self.served.tokenizer
        req = responses.parse_responses_request(
            body,
            self.served.model_name,
            self.served.defaults,
            vision=self.served.frontend is not None,
            images_refused=self.served.vision_refused,
        )
        self._log_left_out("/v1/responses", body, RESPONSES, req.chat)
        gen_request = responses.to_generation_request(
            tok,
            req,
            self.served.defaults,
            self.served.engine.max_context,
            frontend=self.served.frontend,
            max_prompt_tokens=self.served.engine.max_prompt_tokens,
            admit=lambda request: self._admit(request, req.chat),
            proceed=self._proceed,
        )
        responder = responses.ResponsesResponder(
            tok,
            req,
            gen_request.tokens,
            route_thinking=self.served.reasoning_field != "none",
        )
        self._run(
            gen_request,
            responder,
            req,
            sse_events=True,
            headers=responses.HEADERS,
        )


def make_handler(served: Served):
    return type("BeamHandler", (Handler,), {"served": served})


def listen_address(host: str, port: int) -> tuple[socket.AddressFamily, tuple]:
    """The one address a server on `host` listens on: the IPv4 one where the
    name has several, as clients of `localhost` expect. The check of the port
    before the load asks here too."""
    found = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    family, _, _, _, address = min(found, key=lambda a: a[0] != socket.AF_INET)
    return family, address


class BeamServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, served: Served, host: str = "127.0.0.1", port: int = 8000):
        self.address_family, address = listen_address(host, port)
        super().__init__(address, make_handler(served))
        self.served = served

    def server_bind(self) -> None:
        # HTTPServer looks up the name of the address here, which nobody reads: 35 s
        # where nothing answers (2026-12-25, macos-15 runner).
        TCPServer.server_bind(self)
        self.server_name, self.server_port = self.server_address[:2]


def serve(served: Served, host: str, port: int) -> None:
    with BeamServer(served, host, port) as httpd:
        shown = f"[{host}]" if ":" in host else host
        logger.info("listening on http://%s:%d", shown, httpd.server_port)

        def stop(signum, frame):
            # shutdown() blocks until serve_forever returns; not from its thread.
            threading.Thread(target=httpd.shutdown, daemon=True).start()

        signal.signal(signal.SIGTERM, stop)
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            pass
        logger.info("stopped")

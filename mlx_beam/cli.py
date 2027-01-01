"""The `beam` command line."""

import argparse
import hashlib
import json
import math
import platform
import stat
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

from mlx_beam import __version__
from mlx_beam.api.compatibility import MODES

# Where the n-gram table of a model can lie.
SSD, RAM = "ssd", "ram"
NGRAM_PLACES = (SSD, RAM)


def doctor(as_json: bool = False) -> int:
    """Report what this machine offers: Python, MLX, device, memory."""
    report = {
        "mlx_beam": __version__,
        "python": platform.python_version(),
        "platform": f"{platform.system()} {platform.release()} {platform.machine()}",
        "mlx": None,
        "device": None,
        "memory_gb": None,
        "ok": False,
        "error": None,
    }
    try:
        import mlx.core as mx
    except ModuleNotFoundError:
        report["error"] = "mlx is not installed (it runs on Apple silicon only)"
    except ImportError as e:
        # Installed but the extension did not load (Metal unavailable, wrong wheel).
        report["error"] = f"mlx is installed but failed to load: {e!r}"
    else:
        report["mlx"] = getattr(mx, "__version__", "?")
        try:
            info = mx.device_info() if hasattr(mx, "device_info") else {}
            report["device"] = info.get("device_name") or str(mx.default_device())
            mem = info.get("memory_size")
            if mem:
                report["memory_gb"] = round(mem / 2**30, 1)
            report["ok"] = True
        except Exception as e:  # noqa: BLE001 - the error text is the finding
            report["error"] = f"mlx loaded but the device query failed: {e!r}"
    if as_json:
        print(json.dumps(report, indent=2))
    else:
        width = max(len(k) for k in report)
        for key, value in report.items():
            print(f"{key:<{width}}  {value}")
    return 0 if report["ok"] else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="beam", description="B.E.A.M. - Batched Engine for Apple Metal"
    )
    parser.add_argument(
        "--version", action="version", version=f"mlx-beam {__version__}"
    )
    sub = parser.add_subparsers(dest="command")
    p_doctor = sub.add_parser("doctor", help="show Python, MLX, device and memory")
    p_doctor.add_argument("--json", action="store_true", help="machine-readable output")
    p_serve = sub.add_parser("serve", help="serve a model over the OpenAI API")
    add_serve_arguments(p_serve)
    args = parser.parse_args(argv)
    if args.command == "doctor":
        return doctor(as_json=args.json)
    if args.command == "serve":
        return serve(args)
    parser.print_help()
    return 0


def add_serve_arguments(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--model",
        type=_text,
        required=True,
        help="local path or Hugging Face repo id; from a repo id, an image part in a "
        "file of its own is fetched only when an installed package serves it",
    )
    p.add_argument(
        "--model-alias",
        type=_text,
        help="model id shown to clients (default: --model)",
    )
    p.add_argument(
        "--compatibility-mode",
        default="off",
        choices=tuple(MODES),
        help="what happens when a request asks for what the model cannot do: 'off' "
        "refuses it with the reason; 'reasoning' takes what comes nearest for "
        "thinking: the nearest effort level, on where the model has no levels, its "
        "lowest level where it always thinks, and an answer without thinking where "
        "it has none; 'all' also ignores a field without which the answer is still "
        "whole, such as a service tier, and gives a model without vision a note for "
        "an image. The "
        "header x-mlx-beam-adjusted of the answer, the log and "
        "/health.api.compatibility say what was adjusted",
    )
    p.add_argument(
        "--reasoning-field",
        default="reasoning",
        choices=("reasoning", "reasoning_content", "both", "none"),
        help="where a chat completion carries the model's thinking: the field "
        "name(s), or none to leave it in the content, with the markers that the "
        "model writes around it and around its notes to the user",
    )
    p.add_argument(
        "--host",
        type=_text,
        default="127.0.0.1",
        help="address to listen on, IPv4 or IPv6; a name with both listens on IPv4",
    )
    p.add_argument("--port", type=_port, default=8000, help="TCP port to listen on")
    p.add_argument(
        "--allowed-origins",
        nargs="+",
        default=[],
        metavar="ORIGIN",
        help="pages a browser may call the server from and read the answers of; "
        "any other page's Origin gets 403, requests without an Origin header "
        "(CLI, SDKs, curl) are not affected; each one as a browser sends it, "
        "https://app.example without a slash at the end, or * for every page; "
        "null and an entry that no browser sends stop the start; by default none",
    )
    access = p.add_argument_group("access")
    access.add_argument(
        "--api-key",
        type=_text,
        metavar="KEY",
        help="the key every request must carry (Authorization: Bearer or "
        "x-api-key); required off loopback unless --skip-api-key",
    )
    access.add_argument(
        "--skip-api-key",
        action="store_true",
        help="serve without a key on a non-loopback --host, on purpose",
    )
    access.add_argument(
        "--allowed-hosts",
        type=_text,
        nargs="+",
        default=[],
        metavar="HOST",
        help="Host header values accepted next to localhost and --host, e.g. "
        "the machine's name or LAN address behind a wildcard bind; other "
        "hosts get 403",
    )
    template = p.add_argument_group("chat template")
    template.add_argument(
        "--chat-template",
        type=_text,
        help="Jinja text, or the path of a .jinja file, used instead of the "
        "model's own template",
    )
    template.add_argument(
        "--use-default-chat-template",
        action="store_true",
        help="give a model that ships no chat template a plain ChatML one",
    )
    template.add_argument(
        "--chat-template-args",
        type=_json_object,
        default={},
        metavar="JSON",
        help="handed to every template render, e.g. '{\"enable_thinking\": false}'; "
        "a request's own fields and chat_template_kwargs override it. "
        "enable_thinking and reasoning_effort are read as the request fields of "
        "those names, and thinking_budget as max_reasoning_tokens where the template "
        "does not read it; without them the model's own template decides whether it "
        "thinks; a value they do not take and a setting of the renderer, "
        "such as chat_template or bos_token, stop the start, and for the Qwen4 MoE "
        "format so do a switch and a word that contradict each other",
    )
    limits = p.add_argument_group(
        "token limits", "every value counts tokens; each one counts a different set"
    )
    limits.add_argument(
        "--max-context",
        type=_positive_int,
        help="prompt plus generated tokens, a hard cap: a prompt whose reserve "
        "does not fit is a 400, a larger max_tokens is served capped at what "
        "the context holds (default: the model's own context length); on gpt-oss "
        "and Muse the context must also leave the reserve room for the "
        "smallest reasoning block (see --min-response-tokens)",
    )
    limits.add_argument(
        "--max-prompt-tokens",
        type=_positive_int,
        help="prompt tokens, a hard cap below the context: a longer prompt is "
        "a 400; a request's max_prompt_tokens may only lower it",
    )
    limits.add_argument(
        "--max-completion-tokens",
        type=_positive_int,
        default=None,
        help="generated tokens when the client sends no max_tokens / "
        "max_completion_tokens / max_output_tokens; the request overrides, and "
        "the context ends an answer earlier (default: 32768; mlx-lm: --max-tokens)",
    )
    limits.add_argument(
        "--max-reasoning-tokens",
        type=_count,
        help="reasoning tokens (what usage.reasoning_tokens counts) when the "
        "client sends no max_reasoning_tokens; the think block is closed by "
        "force at the budget, once a character or a tool call opener the "
        "model began is whole (up to 3 tokens over it for a character, the "
        "opener's length less 2 for an opener) (default: unbounded); 0 "
        "switches reasoning off for requests that do not ask for it - a "
        "request that switches thinking on (enable_thinking, thinking.type "
        "enabled, an effort word but output_config.effort) is bound by its room "
        "alone; a model that opens its reasoning as a message of its own and "
        "has no switch in its template (gpt-oss, Muse) refuses a budget below "
        "its smallest block, a default already at start, but for 0 with "
        "--compatibility-mode reasoning",
    )
    limits.add_argument(
        "--min-response-tokens",
        type=_count,
        default=0,
        help="tokens kept for the answer after the think block when the client "
        "sends no min_response_tokens; the reasoning budget is cut to leave "
        "them, and a request whose context cannot hold them is a 400 - as is "
        "one in which they leave no room for the smallest reasoning block, on "
        "a model that opens its reasoning as a message of its own and has no "
        "switch in its template (gpt-oss, Muse); limits that refuse every "
        "chat request without limits of its own stop the start",
    )
    sampling = p.add_argument_group(
        "sampling defaults",
        "used when the client sends nothing; a flag beats the model's "
        "generation_config.json, which beats mlx-lm's defaults",
    )
    sampling.add_argument("--temp", type=float, help="temperature")
    sampling.add_argument("--top-p", type=float, help="nucleus sampling")
    sampling.add_argument("--top-k", type=_count, help="top-k sampling (0 = off)")
    sampling.add_argument("--min-p", type=float, help="min-p sampling (0 = off)")
    kv = p.add_argument_group("KV cache")
    kv.add_argument(
        "--kv-bits",
        type=_kv_bits,
        default="auto",
        metavar="{auto,bundled,4,8,off,FILE}",
        help="bits for the KV cache of the full-attention layers: 'auto' takes the "
        "KV profile that the package names in its manifest, else the bits that are "
        "released for the model family, else it quantizes nothing; 'bundled' takes "
        "the profile the checkpoint ships, also one without a manifest "
        "(kv_config.json), and stops the start where there is none; 4 and 8 hold for "
        "every layer that can take them; FILE is a profile of your own, an object "
        '({"bits": 8, "group_size": 64, "layers": {"3": 4}}) or a list '
        '([{"layer_idx": 3, "bits": 4, "group_size": 64}, ...]) whose missing layers '
        "keep full precision; 'off' quantizes nothing, whatever the package names",
    )
    kv.add_argument(
        "--kv-group-size",
        type=_positive_int,
        choices=(32, 64, 128),
        help="group size for --kv-bits 4 or 8 (default: 64); a profile names its own",
    )
    kv.add_argument(
        "--kv-prefill",
        choices=("auto", "exact", "quantized"),
        default="auto",
        help="when a quantized layer becomes quantized: 'auto' takes the mode that "
        "the KV profile names, else the one the package measured for its profile, "
        "else 'exact'; 'exact' keeps "
        "the prompt at model precision while it is prefilled and quantizes at "
        "the handover to decoding (mlx-lm's generate_step with "
        "quantized_kv_start at the prompt's end); a prefix from the prompt cache was "
        "stored quantized, and the rest of the prompt is computed from what that "
        "gives back; 'quantized' writes it "
        "quantized from the first token, which saves the prompt's full-"
        "precision transient (~2 GB for a 64k prompt on a 27B) and on some "
        "models costs accuracy - use it for a profile that was measured with "
        'it (a KV profile may carry "prefill": "quantized")',
    )
    p.add_argument(
        "--max-queued",
        type=_positive_int,
        help="requests allowed to wait for a batch slot; one more is a 503 with "
        "Retry-After (default: unlimited). /health.queued can be higher: it also "
        "counts prompts that wait although a slot is free",
    )
    batching = p.add_argument_group("batching")
    batching.add_argument(
        "--decode-concurrency",
        type=_auto_or_positive_int,
        metavar="{auto,REQUESTS}",
        default="auto",
        help="sequences in one batch, those still prefilled included: 'auto' is 8, or "
        "--prompt-concurrency where that is more, and 1 with --exact-verify on, which "
        "takes no more; the log and /health.batching name the number and the reason",
    )
    batching.add_argument(
        "--prompt-concurrency",
        type=_positive_int,
        help="prompts prefilled in one batch, at most --decode-concurrency "
        "(default: 2, or --decode-concurrency where that is less)",
    )
    batching.add_argument(
        "--prefill-step-size",
        type=_positive_int,
        help="the most prompt tokens per model call while prefilling (default: 2048, "
        "or --prefill-slice where that is more; no limit beside 'auto')",
    )
    batching.add_argument(
        "--prefill-slice",
        type=_auto_or_positive_int,
        metavar="{auto,TOKENS}",
        default="auto",
        help="prompt tokens a prefill runs before decode gets a turn: 'auto' takes as "
        "many as the model reads in about 1 s (at least 512 for each prompt) or, while "
        "an answer is written, 0.5 s (at least 256), and at most what memory has room "
        "for; a number sets the most; /health.prefill_call names what the last call read",
    )
    batching.add_argument(
        "--decode-share",
        type=lambda v: _unit_interval(v, "--decode-share"),
        metavar="SHARE",
        default=0.5,
        help="share of the worker's time decode keeps while a prefill runs (0-1)",
    )
    spec = p.add_argument_group(
        "speculative decoding",
        "off unless asked; a checkpoint that bundles a draft head says so at start",
    )
    spec.add_argument(
        "--draft-model",
        type=_text,
        help="the proposer that drafts tokens for the verify pass: 'bundled' takes "
        "the draft head the checkpoint ships (the package manifest's parts.mtp, "
        "config.json mtp_file, or mtp.* tensors in the shards); a repo or path "
        "for an external drafter is not supported yet",
    )
    spec.add_argument(
        "--exact-verify",
        choices=("auto", "on", "off"),
        default="auto",
        help="how drafts are checked: 'off' checks a cycle's drafts in one fast forward, "
        "which on Metal can round in another way than one-token forwards and so pick "
        "another of two almost equal tokens; 'on' keeps the arithmetic of one-token "
        "forwards, for some speed, so that a request that runs alone gets what the model "
        "writes without drafts; 'auto' is the fast forward for every model. With 'on' "
        "one request runs at a time, also without drafts, since steps that requests "
        "share round in another way; it does not promise that a request sent twice gets "
        "the same text. With drafts the start then stops for a model that it does not "
        "reach (a sliding window as in gpt-oss, Mamba-2 layers, the sparse attention of "
        "DeepSeek-V3.2, one latent for all heads as in DeepSeek-V3); "
        "/health.speculative names the setting and the verify that runs, without drafts "
        "/health.batching names 'on'",
    )
    spec.add_argument(
        "--max-draft-tokens",
        type=_positive_int,
        default=3,
        help="cap on the draft head's drafts per cycle and row; the regulator "
        "picks each cycle's depth up to it from the acceptance and the cycle "
        "cost it measures per batch width, a lookup's copies run to "
        "--max-lookup-tokens (default: 3)",
    )
    spec.add_argument(
        "--lookup",
        action="store_true",
        help="draft from the request's own context: when its last "
        "--min-lookup-match tokens occurred before, the tokens that followed "
        "are proposed, for any model the verify path serves, no draft head "
        "needed; beside --draft-model bundled the lookup goes first, and where "
        "it finds nothing the head drafts, as deep as pays off",
    )
    spec.add_argument(
        "--max-lookup-tokens",
        type=_positive_int,
        # Placeholder: a cycle of 16 drafts cost 289 ms, of 15 164 ms, a plain
        # step 86 ms (27B 5-bit, greedy, 2026-12-06, M4 Pro 64 GB).
        default=16,
        help="most drafts a lookup hands out per cycle and row, whatever depth "
        "the regulator picks for the head, at most 32; a row whose long copies "
        "fail is cut to 8 and probes again (default: 16)",
    )
    spec.add_argument(
        "--min-lookup-match",
        type=int,
        # Placeholder: mlx-dspark's minimum.
        default=3,
        help="tokens that must match before the lookup drafts, from 2 to 16 "
        "(default: 3)",
    )
    cache = p.add_argument_group("prompt cache")
    cache.add_argument(
        "--prompt-cache-size",
        type=_positive_int,
        default=16,
        help="stored prefixes: a number of entries, not a size in bytes",
    )
    cache.add_argument(
        "--prompt-cache-bytes",
        type=_positive_int,
        help="RAM budget in bytes for the stored prefixes (default: unlimited), "
        "separate from the caches of running requests; a conversation it has no room "
        "for is not stored",
    )
    cache.add_argument(
        "--prompt-cache-dir",
        type=_text,
        metavar="DIR",
        help="directory the store is written to on a clean stop and read back "
        "from after start, one folder per model revision and KV layout; "
        "anything else in it but Finder's .DS_Store file stops the start "
        "(default: none; the store lives in RAM only)",
    )
    cache.add_argument(
        "--prompt-cache-save-seconds",
        type=_non_negative_float,
        metavar="SECONDS",
        default=8.0,
        help="time budget for writing the store on a stop; system entries go "
        "first, then conversations newest first, the rest is dropped",
    )
    cache.add_argument(
        "--prompt-cache-disk-bytes",
        type=_positive_int,
        default=100 * 1024**3,
        help="cap on the prompt cache's folders in --prompt-cache-dir across "
        "model revisions and layouts: at the start and at each save, other "
        "folders go while they exceed it, the least recently saved first, "
        "never one another process holds",
    )
    p.add_argument_group("memory").add_argument(
        "--max-memory-bytes",
        type=_positive_int,
        metavar="BYTES",
        help="limit for the memory of the whole process as the system counts it, with "
        "the weights and what is held beside MLX, but for images that are read and large "
        "requests that wait; near it stored prefixes go first, "
        "then new prompts wait, then the youngest answers pause until there is room "
        "(default: none, only the limit of the device). A tenth of the room beside "
        "the model stays free, at least 96 MiB, and more where the work of the model "
        "takes more for a moment. A paused answer waits in --prompt-cache-dir and goes "
        "on as it was; without that folder, or where its file cannot be written or read, "
        "its text is read again, which can round in another way. /health.memory_limit "
        "says what is used",
    )
    memory = p.add_argument_group(
        "weights on disk",
        "every weight is held in memory unless a flag here, or the package, leaves a "
        "part in the checkpoint's files",
    )
    memory.add_argument(
        "--ngram-table",
        default="auto",
        choices=("auto", *NGRAM_PLACES),
        help="where the n-gram table of a Qwen4 MoE checkpoint lies: 'ssd' leaves it "
        "in the checkpoint's files and reads the rows of the tokens at hand and of "
        "the next part of a prompt, with the same result bit for bit, and stops the "
        "start where the checkpoint has no table that can be read so; 'ram' holds it "
        "in memory; 'auto' does what the package names in its manifest, else 'ram', "
        "also where a table named 'ssd' cannot be read so. "
        "/health.ngram_table says what holds and who decided, /health.streamed "
        "reports the reads",
    )
    p.add_argument(
        "--trust-remote-code",
        action="store_true",
        help="run code shipped inside the checkpoint: its model_file, tokenizer or processor",
    )
    p.add_argument(
        "--log-level",
        default="INFO",
        type=str.upper,
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        help="how much the server log says",
    )


def _json_object(text: str) -> dict:
    try:
        value = json.loads(text)
    except json.JSONDecodeError as e:
        raise argparse.ArgumentTypeError(f"not JSON: {e.msg}") from None
    if not isinstance(value, dict):
        raise argparse.ArgumentTypeError("must be a JSON object")
    return value


# transformers' former default: ChatML, for models that ship no template.
DEFAULT_CHAT_TEMPLATE = (
    "{% for message in messages %}"
    "{{ '<|im_start|>' + message['role'] + '\\n' + message['content'] + '<|im_end|>\\n' }}"
    "{% endfor %}"
    "{% if add_generation_prompt %}{{ '<|im_start|>assistant\\n' }}{% endif %}"
)


def _text(value: str) -> str:
    """An empty value is a variable that was not set in the caller's shell."""
    if not value.strip():
        raise argparse.ArgumentTypeError(
            "must not be empty; leave the flag out instead"
        )
    return value


def _kv_bits(value: str) -> int | str:
    """A number of bits, a word or the path of a profile."""
    if value in ("4", "8"):
        return int(value)
    if value.lstrip("+-").replace(".", "", 1).isdigit():
        raise argparse.ArgumentTypeError("must be 4 or 8")
    return _text(value)


def _unit_interval(value: str, flag: str) -> float:
    x = float(value)
    if not 0.0 <= x <= 1.0:
        raise argparse.ArgumentTypeError(f"{flag} must be between 0 and 1")
    return x


def _positive_int(value: str) -> int:
    """A count that must be at least 1: a prefill of width 0 never advances
    and a concurrency of 0 admits nobody - argparse refuses them here
    instead of the engine hanging on them."""
    try:
        x = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{value!r} is not an integer") from None
    if x < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return x


def _auto_or_positive_int(value: str) -> int | str:
    return value if value == "auto" else _positive_int(value)


def _port(value: str) -> int:
    x = _positive_int(value)
    if x > 65535:
        raise argparse.ArgumentTypeError("must be at most 65535")
    return x


def _non_negative_float(value: str) -> float:
    try:
        x = float(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{value!r} is not a number") from None
    if x < 0:
        raise argparse.ArgumentTypeError("must not be negative")
    if not math.isfinite(x):
        raise argparse.ArgumentTypeError("must be a finite number")
    return x


def _count(value: str) -> int:
    """A count that may be 0 (off, none reserved)."""
    try:
        x = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{value!r} is not an integer") from None
    if x < 0:
        raise argparse.ArgumentTypeError("must not be negative")
    return x


def chat_template_from_args(args) -> str | None:
    """The --chat-template text: read from the file when the value names one.
    A text that is no template is refused, such as a typo in the path or the
    name of a format: it would be every prompt, whatever the messages are."""
    value = args.chat_template
    if value is None:
        return None
    path = Path(value)
    try:
        is_file = path.is_file()
    except OSError:
        # A template's text is longer than a file name may be.
        is_file = False
    try:
        text = path.read_text(encoding="utf-8") if is_file else value
    except (OSError, UnicodeDecodeError) as e:
        raise StartupError(f"--chat-template {value}: {e}") from None
    if "{{" in text or "{%" in text:
        return text
    # Without either, every prompt would be this text, and no message in it.
    if is_file:
        problem = "the file is no Jinja template, it has no {{ and no {%"
    elif value.endswith((".jinja", ".j2", ".txt")) or "/" in value:
        problem = "no such file"
    else:
        problem = (
            "no file has this name, and as a Jinja template it has no {{ and no {%; "
            "give the path of a .jinja file or the text of a template"
        )
    raise StartupError(f"--chat-template {value}: {problem}")


class StartupError(ValueError):
    """A flag, file or environment the server cannot start with; `serve`
    logs it and exits with 3, whether it surfaces before or after the
    load. argparse's own refusals keep exit code 2."""


def kv_policy_from_args(args):
    """The KV policy the operator set, or None where --kv-bits leaves it to the
    checkpoint (auto, bundled). A profile is read here, before the model."""
    from mlx_beam.engine import KVPolicy
    from mlx_beam.engine.kv_profile import read_profile

    word = args.kv_bits
    if word in ("auto", "bundled"):
        return None
    if word == "off":
        return KVPolicy(source="flag")
    if isinstance(word, int):
        return KVPolicy(bits=word, group_size=args.kv_group_size or 64, source="flag")
    if not Path(word).is_file():
        raise StartupError(
            f"--kv-bits {word}: no such file; it takes auto, bundled, 4, 8, off or the "
            "path of a KV profile"
        )
    try:
        policy = read_profile(Path(word))
    except ValueError as e:
        raise StartupError(f"--kv-bits {e}") from None
    return replace(policy, source="flag", profile=word)


def check_idle_flags(args, policy) -> None:
    """Refuses a flag that was set and can change nothing, since what it belongs
    to is off or another limit comes first. A flag set to its default is not
    told from one left out."""
    from mlx_beam.engine.core import PREFILL_STEP_SIZE

    parser = argparse.ArgumentParser()
    add_serve_arguments(parser)
    needs = {
        # A profile names the size itself.
        "kv_group_size": (args.kv_bits in (4, 8), "--kv-bits 4 or 8"),
        # Without bits the prompt is written exactly in any case. Whether the
        # checkpoint brings some is not known yet.
        "kv_prefill": (
            policy is None or policy.quantizes or args.kv_prefill == "exact",
            "--kv-bits 4, 8 or a KV profile with bits",
        ),
        "max_draft_tokens": (args.draft_model, "--draft-model bundled"),
        "max_lookup_tokens": (args.lookup, "--lookup"),
        "min_lookup_match": (args.lookup, "--lookup"),
        "prompt_cache_save_seconds": (args.prompt_cache_dir, "--prompt-cache-dir"),
        "prompt_cache_disk_bytes": (args.prompt_cache_dir, "--prompt-cache-dir"),
        "prefill_step_size": (
            args.prefill_slice == "auto"
            or args.prefill_step_size in (None, PREFILL_STEP_SIZE)
            or args.prefill_step_size <= args.prefill_slice,
            f"a --prefill-slice as large (it is {args.prefill_slice})",
        ),
    }
    for name, (active, partner) in needs.items():
        value = getattr(args, name)
        if active or value == parser.get_default(name):
            continue
        flag = f"--{name.replace('_', '-')}"
        shown = f"{value:g}" if isinstance(value, float) else value
        raise StartupError(
            f"{flag} {shown} has no effect without {partner}: add that, or leave "
            f"{flag} out"
        )


def choose_kv_policy(args, told, folder: Path, *, check, family, choices, log):
    """The KV policy of this start, in the order of `Choices.make`. `told` is what
    `kv_policy_from_args` gave. `check` gets a policy that names layers, with its
    prefill mode; its ValueError says why the model cannot carry it."""
    from mlx_beam.choice import Choice
    from mlx_beam.engine import KVPolicy
    from mlx_beam.engine.kv_profile import (
        bundled_profile,
        is_bundled,
        measured_prefill,
        read_measured,
    )
    from mlx_beam.package import read_manifest

    manifest = read_manifest(folder)
    mode = {"mode": args.kv_prefill}
    told_prefill = None if args.kv_prefill == "auto" else Choice(mode, "flag")

    def carried(policy: KVPolicy, measured: Any = None) -> KVPolicy:
        """The policy with its prefill mode, when the model carries the two together.
        `measured` is what the package names for this profile."""
        prefill = choices.make(
            "parts.kv_config.prefill",
            Choice(policy.prefill, policy.prefill_source),
            user=told_prefill,
            package=measured if policy.prefill_source == "default" else None,
            read=read_measured,
        )
        policy = replace(policy, prefill=prefill.value, prefill_source=prefill.source)
        if policy.names_layers:
            check(policy)
        return policy

    def read(word: object) -> KVPolicy:
        if not isinstance(word, KVPolicy):
            policy = bundled_profile(folder, manifest)
        elif is_bundled(word, folder, manifest):
            policy = word
        else:
            return carried(word)
        return carried(policy, measured_prefill(manifest))

    user = None if args.kv_bits == "auto" else Choice(told or "bundled", "flag")
    try:
        choice = choices.make(
            "parts.kv_config",
            Choice(carried(KVPolicy()), "default"),
            user=user,
            package=(manifest or {}).get("parts", {}).get("kv_config"),
            family=_released_kv_policy(family, carried, log),
            read=read,
        )
    except ValueError as e:
        raise StartupError(
            f"--kv-bits {args.kv_bits}: {e}; {_way_out(args.kv_bits, e)}"
        ) from None
    policy = replace(choice.value, source=choice.source)
    if args.kv_prefill == "quantized" and not policy.quantizes:
        missed = [m for m in choices.missed if m.startswith("parts.kv_config: ")]
        why = f" ({missed[0]})" if missed else ""
        raise StartupError(
            "--kv-prefill quantized has no effect: no layer of the KV cache is "
            f"quantized{why}; set --kv-bits, or leave --kv-prefill out"
        )
    return policy


def _way_out(word: int | str, problem: ValueError) -> str:
    fits = getattr(problem, "fits", None)
    if fits is None:
        return "leave --kv-bits out"
    if word in (4, 8):
        return f"set --kv-group-size {fits}, or leave --kv-bits out"
    return "change group_size in the profile, or leave --kv-bits out"


def _released_kv_policy(family, carried, log):
    """The bits released for the model family, when this checkpoint carries them."""
    from mlx_beam.engine import KVPolicy
    from mlx_beam.foreign_text import one_line

    measured = family.kv_bits if family else None
    if measured is None or not measured.released:
        return None
    try:
        return carried(KVPolicy(bits=measured.bits))
    except ValueError as e:
        log.info(
            "kv: %d bits are released for this model family, and this checkpoint "
            "cannot take them: %s",
            measured.bits,
            one_line(e),
        )
        return None


def hint_at_kv_profile(args, folder: Path, log) -> None:
    """A profile that no manifest names is used only when it is asked for."""
    from mlx_beam.engine.kv_profile import bundled_name
    from mlx_beam.package import read_manifest

    if args.kv_bits != "auto" or read_manifest(folder) is not None:
        return
    if shipped := bundled_name(folder, None):
        log.info(
            "%s ships a KV profile (%s); pass --kv-bits bundled to use it",
            args.model,
            shipped,
        )


def prepare_prompt_cache_dir(path: str) -> Path:
    """The directory --prompt-cache-dir names, created with mode 0700 and no
    ACL; one that exists must be ours, private and hold only what the cache
    writes (and Finder's own file), or the server does not start: the cache
    is the conversations in another form, and its sweep deletes."""
    from mlx_beam.engine import persist, private_dir

    directory = Path(path)
    if not directory.exists():
        # The folder that takes the name is checked as one that exists: another
        # process can make it meanwhile, or another account swap it in.
        try:
            private_dir.make_private_dir(directory)
        except FileExistsError:
            pass
        except (private_dir.NotPrivate, OSError) as e:
            raise StartupError(f"--prompt-cache-dir {path}: {e}") from e
    if not directory.is_dir():
        raise StartupError(f"--prompt-cache-dir {path}: not a directory")
    reason = private_dir.why_open(directory)
    if reason:
        raise StartupError(f"--prompt-cache-dir {path}: {reason}")
    foreign = persist.foreign_entries(path)
    if len(foreign) == 1:
        # lstat: a link is never followed to find out what it points to.
        is_file = stat.S_ISREG((directory / foreign[0]).lstat().st_mode)
        remedy = "remove it or name" if is_file else "name"
        raise StartupError(
            f"--prompt-cache-dir {path}: holds an entry the prompt cache did not "
            f"write, {foreign[0]!r}; {remedy} a directory of its own"
        )
    if foreign:
        raise StartupError(
            f"--prompt-cache-dir {path}: holds {len(foreign)} entries the prompt "
            f"cache did not write, {foreign[0]!r} first; name a directory of its own"
        )
    return directory


# The packages that compute an image's features; each may change what the
# same picture becomes without the frontend package changing.
VISION_LIBRARIES = ("transformers", "torch", "torchvision", "pillow", "mistral-common")


def _named_version(package: str, version) -> str:
    if not version or version == "0.0.0+unknown":
        raise StartupError(
            f"{package} names no version ({version!r}); a build without one cannot "
            "own a prompt cache namespace"
        )
    return version


def _installed(name: str) -> str | None:
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version(name)
    except PackageNotFoundError:
        return None


def _settings_digest(frontend) -> str:
    """SHA-256 of the processor's effective image settings: the image
    processor's `to_dict()`, or mistral-common's image config."""
    import dataclasses

    from mlx_beam.chat_formats.mistral_common import image_config

    renderer = getattr(frontend, "renderer", None)
    if renderer is not None:
        try:
            config = image_config(renderer)
        except AttributeError as e:
            raise StartupError(
                f"the renderer {type(renderer).__name__} names no image settings: {e}"
            ) from None
        settings = (
            dataclasses.asdict(config)
            if dataclasses.is_dataclass(config)
            else vars(config)
        )
    else:
        # The frontend's own when it has one (a prompt the engine renders).
        processor = getattr(frontend, "image_processor", None) or getattr(
            getattr(frontend, "processor", None), "image_processor", None
        )
        if processor is None or not hasattr(processor, "to_dict"):
            raise StartupError(
                "the frontend's processor names no image settings "
                "(no image_processor.to_dict)"
            )
        settings = processor.to_dict()
    canonical = json.dumps(settings, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canonical.encode()).hexdigest()


def log_template_edits(tokenizer, log, source: str = "model") -> None:
    """`source`: where the template came from, as `/health.template` has it."""
    from mlx_beam.api import turns

    edits = turns.describe_edits(tokenizer)
    if edits is None:
        return
    if edits["active"]:
        log.info("template: rendered with the edits for %s", edits["active"])
    elif source != "model":
        log.info("template: rendered as it is given, without the server's edits")
    else:
        log.warning(
            "template: rendered as it is, none of the edits fits it (there are some "
            "for %s); /health.template.text_before_a_call says what that means for "
            "a turn with a tool call",
            "; ".join(edits["known"]),
        )


def cache_identity(model_path: Path, frontend, proposer) -> dict:
    """What a stored entry must match beyond its tokens: the model's files
    (hashed config and index, every weight file by path, size and mtime -
    no reading), the mlx and mlx-beam versions, the vendored mlx-lm commit,
    the vision frontend's preprocessing and vendored tower commit, and the
    draft head's digest."""
    import importlib

    import mlx.core as mx

    from mlx_beam._vendor import mlx_lm as vendored
    from mlx_beam.package import sha256_of

    def digest(name: str) -> str | None:
        file = model_path / name
        return sha256_of(file) if file.is_file() else None

    weights = []
    for file in sorted(model_path.rglob("*.safetensors")):
        st = file.stat()
        weights.append(
            [file.relative_to(model_path).as_posix(), st.st_size, st.st_mtime_ns]
        )
    # A Hugging Face snapshot carries its commit in the path; a local path
    # has none, its files tell.
    snapshot = model_path.name if model_path.parent.name == "snapshots" else None
    identity = {
        "model": {
            "snapshot": snapshot,
            "config": digest("config.json"),
            "index": digest("model.safetensors.index.json"),
            "kv_config": digest("kv_config.json"),
            "weights": weights,
        },
        "mlx": mx.__version__,
        "engine": _named_version("mlx-beam", __version__),
        # An editable checkout keeps its version over a moved pin.
        "mlx_lm": vendored.UPSTREAM_COMMIT,
        "vision": None,
        "head_digest": None,
    }
    if frontend is not None:
        described = frontend.describe()
        top = type(frontend).__module__.partition(".")[0]
        package = getattr(importlib.import_module(top), "__version__", None)
        identity["vision"] = {
            "provider": described.get("provider"),
            "family": described.get("family"),
            # An editable checkout keeps its version over a moved tower pin.
            "vendored": described.get("vendored"),
            "processor": described.get("processor"),
            # What the frontend does to an image ahead of the processor.
            "images": described.get("images"),
            "preprocessor_config": digest("preprocessor_config.json"),
            "processor_config": digest("processor_config.json"),
            "package": _named_version(top, package),
            "libraries": {name: _installed(name) for name in VISION_LIBRARIES},
            "settings": _settings_digest(frontend),
            # What the prefill did with an image, the attention mask too.
            "needs": sorted(getattr(frontend, "needs", ())),
        }
    if proposer is not None:
        identity["head_digest"] = _head_digest(model_path, proposer.describe())
    return identity


def _head_digest(model_path: Path, info: dict) -> str | None:
    """What a draft head's sidecar must match: the head's files by path,
    size and mtime - the weights' measure, no reading - the package
    manifest's SHA-256 when it names one, and the quantization the loader
    gave them. None for a proposer without files of its own."""
    from mlx_beam.package import part, read_manifest

    files = info.get("files")
    if not files:
        return None
    stats = []
    for name in files:
        st = (model_path / name).stat()
        stats.append([name, st.st_size, st.st_mtime_ns])
    mtp = part(read_manifest(model_path), "mtp") or {}
    parts = {
        "files": stats,
        "sha256": mtp.get("sha256"),
        "form": info.get("form"),
        "bits": info.get("bits"),
        "group_size": info.get("group_size"),
        "norms_shifted": info.get("norms_shifted"),
    }
    # Only where present: the other forms keep the digests they had.
    if "packings" in info:
        parts["packings"] = info["packings"]
    canonical = json.dumps(parts, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()


def proposer_from_args(args, model, model_path: Path, log, loaded_head=None, read=None):
    """The proposer the flags name, or None: the bundled head
    (`--draft-model bundled`), the lookup (`--lookup`), or both chained,
    the lookup first. A checkpoint that ships a head but was started
    without the flag gets a hint, not a default. `loaded_head`: what
    `load_bundled_head` gave, when it was called before. `read`: see there."""
    from mlx_beam.engine.lookup import ChainedProposer, LookupProposer
    from mlx_beam.engine.proposer import (
        BundledHeadProposer,
        bundled_head_files,
        load_bundled_head,
    )
    from mlx_beam.foreign_text import one_line

    check_speculative_flags(args)
    head = None
    if not args.draft_model:
        try:
            files, _ = bundled_head_files(model_path, verify=False)
            log.info(
                "%s bundles a draft head (%s); pass --draft-model bundled to use it",
                args.model,
                one_line(", ".join(str(f.relative_to(model_path)) for f in files)),
            )
        except (OSError, ValueError):
            pass
    else:
        module, info = loaded_head or load_bundled_head(model, model_path, read)
        head = BundledHeadProposer(model, module, args.max_draft_tokens, info)
    if not args.lookup:
        return head
    lookup = LookupProposer(args.min_lookup_match, args.max_lookup_tokens)
    return lookup if head is None else ChainedProposer(lookup, head)


def check_speculative_flags(args) -> None:
    """What the speculative flags may say, checked before the load."""
    if args.draft_model and args.draft_model != "bundled":
        raise StartupError(
            "only --draft-model bundled (the checkpoint's own draft head) is "
            "supported at this stage; an external drafter comes with a later "
            "release"
        )
    # One token matches almost anywhere, two is the least that copies; every
    # width check prefills the warm-up's min_match + 1 tokens (placeholder).
    if not 2 <= args.min_lookup_match <= 16:
        raise StartupError("--min-lookup-match must be from 2 to 16")
    # Placeholder: its one reason, the kernels' warm-up check of every
    # width, is gone; a run with the lookup measures whether a bound is needed.
    if args.max_lookup_tokens > 32:
        raise StartupError("--max-lookup-tokens must be at most 32")


def check_template_args(native_format: str | None, args) -> None:
    """`ValueError` before the load for `--chat-template-args` that every
    request would be refused for: a setting of the renderer, a switch that cannot
    be read, and, where the built-in format checks the pair, an unknown effort
    word or one that contradicts the switch."""
    from mlx_beam import chat_formats
    from mlx_beam.api.reasoning import server_args_problem

    checks_pair = (
        native_format is not None
        and chat_formats.by_name(native_format).checks_effort_pair
    )
    problem = server_args_problem(args.chat_template_args or {}, checks_pair)
    if problem:
        raise ValueError(f"--chat-template-args: {problem}")


def check_own_settings(tokenizer, args) -> None:
    """`ValueError` for `--chat-template-args` that this tokenizer or its renderer
    keeps for itself, an effort word its template does not know, or a
    `thinking_budget` that is no count; `check_template_args` knows what holds for
    every model."""
    from mlx_beam.api.errors import ApiError
    from mlx_beam.api.reasoning import check_server_args

    try:
        check_server_args(tokenizer, args.chat_template_args or {})
    except ApiError as e:
        raise StartupError(f"--chat-template-args: {e.message}") from None


def check_kernels_coverage(config_dir: Path, args) -> None:
    """Under `--exact-verify on` with a proposer, stop the start before
    the load when the kernels do not cover the model: config.json read
    through the loader's own configuration class, its defaults for the
    values the file leaves out."""
    proposing = getattr(args, "lookup", False) or args.draft_model
    if not proposing or args.exact_verify != "on":
        return
    from mlx_beam._vendor.mlx_lm.utils import _get_classes
    from mlx_beam.engine.exact import kernels_gap

    config = read_config(config_dir)
    try:
        if config.get("model_file") is not None:
            # Its own class comes with the download; the engine checks it.
            return
        _, args_class = _get_classes(config)
        model_args = args_class.from_dict(config)
    # A class may refuse a value in any way (NotImplementedError included);
    # each is a reason not to start.
    except Exception as e:  # noqa: BLE001
        raise StartupError(
            f"--exact-verify on: cannot read {config_dir / 'config.json'} "
            f"for the coverage of the exact kernels: {e!r}"
        ) from e
    gap = kernels_gap(model_args)
    if gap is not None:
        raise StartupError(
            f"--exact-verify on cannot serve {config['model_type']}: {gap}"
        )


# What the tokenizer's libraries read of a folder, each a JSON object.
TOKENIZER_FILES = (
    "tokenizer_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "tokenizer.json",
)


def reason_of(error: Exception, folder: Path, files: tuple[str, ...]) -> str:
    """Why the files could not be read: the first one that holds no JSON object,
    which the errors of the libraries do not name, else the error itself."""
    from mlx_beam.package import read_object

    for name in files:
        if not (folder / name).is_file():
            continue
        try:
            read_object(folder / name)
        except (OSError, ValueError) as e:
            return str(e)
    # The text of a KeyError or an AttributeError says nothing alone.
    return str(error) if isinstance(error, (OSError, ValueError)) else repr(error)


def check_tokenizer_names(folder: Path) -> None:
    """ValueError for a file outside the checkpoint that its tokenizer names:
    transformers takes the name as it is, that of code too."""
    from mlx_beam.package import read_object, refuse_outside

    for file in ("config.json", "tokenizer_config.json"):
        if not (folder / file).is_file():
            continue
        config = read_object(folder / file)
        for name in _texts(config.get("fast_tokenizer_files")):
            refuse_outside(name, f"{file}: fast_tokenizer_files")
        for name in _texts(config.get("auto_map")):
            # `repo--module.Class` is code of another repository of the Hub, and
            # transformers takes a folder of this machine for the repo as well.
            for part in name.split("--"):
                refuse_outside(part, f"{file}: auto_map")


def _texts(value: Any) -> list[str]:
    """The texts in a value of a checkpoint's JSON, at any place in it."""
    if isinstance(value, dict):
        value = list(value.values())
    if isinstance(value, list):
        return [text for item in value for text in _texts(item)]
    return [value] if isinstance(value, str) else []


def read_config(folder: Path) -> dict:
    """config.json as the loader reads it, with the end token of
    generation_config.json."""
    from mlx_beam._vendor.mlx_lm.utils import load_config

    try:
        config = load_config(folder)
    except Exception as e:  # noqa: BLE001 - a file of any shape
        raise StartupError(reason_of(e, folder, ("config.json",))) from e
    if not isinstance(config, dict):
        raise StartupError(f"{folder / 'config.json'} holds no JSON object")
    return config


def check_quantization(folder: Path) -> None:
    """Stops the start for weights in a format of another tool that the load
    refuses: the settings are there without the weights."""
    from mlx_beam._vendor.mlx_lm.utils import (
        quantization_for_mlx,
        stated_quantization,
    )

    config = read_config(folder)
    own = config.get("quantization")
    if own is not None:
        sizes = own if isinstance(own, dict) else {}
        missing = [name for name in ("group_size", "bits") if name not in sizes]
        if missing:
            raise StartupError(
                f"{folder / 'config.json'}: quantization has no "
                f"{' and no '.join(missing)}"
            )
        return
    try:
        stated = stated_quantization(config, folder)
        if stated:
            quantization_for_mlx(stated)
    except Exception as e:  # noqa: BLE001 - settings of any shape
        reason = reason_of(e, folder, ("hf_quant_config.json",))
        raise StartupError(
            f"beam cannot read the weights of this checkpoint: {reason}; use a "
            "conversion of the model for MLX"
        ) from e


def model_without_weights(config_dir: Path, trust_remote_code: bool) -> Any | None:
    """The model as config.json alone builds it, for the checks that need its
    layers, caches and sizes: its arrays are lazy, and nothing reads them. None
    for a checkpoint that builds it with code of its own, which stops the start
    when that code may not run."""
    from mlx_beam._vendor.mlx_lm.utils import _get_classes
    from mlx_beam.package import file_inside

    config = read_config(config_dir)
    own_code = config.get("model_file")
    if own_code is not None:
        file_inside(own_code, "config.json: model_file")
    try:
        if own_code is None:
            model_class, args_class = _get_classes(config)
            # As the load leaves it: some forwards take another path in training.
            return model_class(args_class.from_dict(config)).eval()
    # A class may refuse a value in any way; the load would meet the same.
    except Exception as e:  # noqa: BLE001
        reason = e if isinstance(e, ValueError) else repr(e)
        raise StartupError(
            f"no model can be built from {config_dir / 'config.json'}: {reason}"
        ) from e
    if trust_remote_code:
        return None
    raise StartupError(
        f"config.json builds the model with the checkpoint's own code, {own_code!r}, "
        "and it does not run without --trust-remote-code; pass the flag if you trust "
        "the checkpoint"
    )


def check_model_flags(args, model, policy) -> bool:
    """Stops the start for a flag this model cannot carry. The engine's warm-up
    asks the same of the loaded model. False when only that tells whether the model
    carries the KV policy."""
    import logging

    from mlx_beam.engine import persist
    from mlx_beam.engine.kv import for_store, make_request_cache
    from mlx_beam.engine.trace import check_caches

    caches = make_request_cache(model, policy)
    is_known = check_caches(model, policy, drafts=False)
    if not is_known:
        logging.getLogger("beam").info(
            "caches: the forward of this model asks for a value, so they are checked "
            "with its weights"
        )
    if args.prompt_cache_dir:
        _named_version("mlx-beam", __version__)
        classes = persist.unsupported(for_store(caches))
        if classes:
            raise StartupError(
                "prompt cache: the store on disk does not carry the cache classes of "
                f"this model ({', '.join(classes)}); leave --prompt-cache-dir unset"
            )
    if args.draft_model or args.lookup:
        flag = f"--draft-model {args.draft_model}" if args.draft_model else "--lookup"
        try:
            check_caches(model, policy, drafts=True)
        except ValueError as e:
            raise StartupError(f"{flag}: {e}; leave the flag out") from None
    return is_known


def check_template_flags(args, tokenizer) -> None:
    """Stops the start for a template flag that no request could be served with,
    or that the template never reads."""
    import logging

    from jinja2 import TemplateSyntaxError

    from mlx_beam.api.reasoning import unread_template_args

    if args.chat_template is not None:
        try:
            tokenizer.apply_chat_template(
                [{"role": "user", "content": "hi"}],
                add_generation_prompt=True,
                tokenize=False,
            )
        except TemplateSyntaxError as e:
            raise StartupError(
                f"--chat-template: line {e.lineno} is no Jinja: {e.message}"
            ) from None
        except Exception as e:  # noqa: BLE001 - it may take other conversations
            logging.getLogger("beam").warning(
                "--chat-template refuses a single user message: %s", e
            )
    unread = unread_template_args(tokenizer, args.chat_template_args)
    if unread:
        raise StartupError(
            f"--chat-template-args: the chat template of this model reads no "
            f"{unread[0]!r}, and it renders requests with images too; check the name"
        )


def choose_table_place(args, choices, folder: Path):
    """The Choice of where the n-gram table lies, by the config.json in `folder`; None
    for a model without one."""
    from mlx_beam.choice import Choice
    from mlx_beam.engine.ngram_table import check_family
    from mlx_beam.foreign_text import shown

    def read(place: object) -> str:
        if place not in NGRAM_PLACES:
            raise ValueError(f"the place is {shown(place)}, not {SSD} or {RAM}")
        if place == SSD:
            check_family(folder)
        return place

    asked = args.ngram_table
    try:
        place = choices.make(
            "ngram_table",
            Choice(RAM, "default"),
            user=None if asked == "auto" else Choice(asked, "flag"),
            package=choices.take("ngram_table"),
            read=read,
        )
    except ValueError as e:
        raise ValueError(f"--ngram-table {asked}: {e}") from None
    try:
        check_family(folder)
    except ValueError:
        return None
    return place


def log_streamed_table(table: dict, log) -> None:
    log.info(
        "n-gram table on disk: %d rows, %.2f GB in %d %s over %d files",
        table["rows"],
        table["bytes"] / 1e9,
        table["groups"],
        table["layout"],
        table["files"],
    )
    late = table["late_rows"]
    log.info(
        "n-gram rows of a decode step: %s",
        (
            "a kernel waits for them while they are read"
            if late["wait"] == "kernel"
            else f"read before the step is sent off ({late['reason']})"
        ),
    )


def idle_on_this_model(args, tokenizer) -> list[str]:
    """What was set and changes nothing because of the model. No reason to stop:
    a launcher sets such flags for every model alike."""
    from mlx_beam.api.reasoning import THINKING_ARGS, can_think

    idle = []
    if not can_think(tokenizer):
        if args.max_reasoning_tokens is not None:
            idle.append("--max-reasoning-tokens: this model does not think")
        idle += [
            f"--chat-template-args {name}: this model does not think"
            for name in THINKING_ARGS
            if name in args.chat_template_args
        ]
    return idle


def default_flags(args) -> dict:
    """The request defaults the flags set (None: not set)."""
    return {
        "max_completion_tokens": args.max_completion_tokens,
        "temperature": args.temp,
        "top_p": args.top_p,
        "top_k": args.top_k,
        "min_p": args.min_p,
        "chat_template_args": args.chat_template_args or None,
        "max_reasoning_tokens": args.max_reasoning_tokens,
        "compatibility_mode": (
            None if args.compatibility_mode == "off" else args.compatibility_mode
        ),
        "min_response_tokens": args.min_response_tokens or None,
    }


def probe_port(host: str, port: int) -> None:
    """Bind and release the listening socket once, before the load: an
    occupied port or a bad host fails in a second, not after the weights."""
    import socket

    from mlx_beam.server import listen_address

    try:
        family, address = listen_address(host, port)
    except (OSError, ValueError) as e:
        raise StartupError(f"cannot listen on {host}:{port}: {e}") from None
    with socket.socket(family, socket.SOCK_STREAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind(address)
        except OSError as e:
            raise StartupError(f"cannot listen on {host}:{port}: {e}") from None


def serve(args) -> int:
    import logging

    from mlx_beam import families, modalities, package, renderer
    from mlx_beam._vendor.mlx_lm.utils import (
        load_model,
        load_tokenizer,
    )
    from mlx_beam.api.access import Access, check_allowed_origins
    from mlx_beam.api.chat import utf8_table
    from mlx_beam.api.default_request import (
        check_default_request,
        check_default_thinking,
    )
    from mlx_beam.api.defaults import RequestDefaults
    from mlx_beam.choice import Choices
    from mlx_beam.download import (
        fetch_config,
        fetch_manifest,
        fetch_weights,
        fetch_without_weights,
        missing_shards,
    )
    from mlx_beam.engine import Engine, EngineDead, batch_rows
    from mlx_beam.engine.core import why_so_many
    from mlx_beam.engine.decode_buffer import (
        MLX,
        limits_of_the_environment,
        read_limits,
    )
    from mlx_beam.engine.memory import LimitTooLow, MemoryLimit
    from mlx_beam.engine.proposer import bundled_head_names, load_bundled_head
    from mlx_beam.engine.trace import check_caches, check_loaded
    from mlx_beam.foreign_text import one_line
    from mlx_beam.server import Served
    from mlx_beam.server import serve as run_server

    logging.basicConfig(
        level=args.log_level.upper(), format="%(asctime)s %(levelname)s %(message)s"
    )
    log = logging.getLogger("beam")
    manifest = memory_limit = None

    def refuse(problem: object) -> int:
        """The reason in the log, which may quote the checkpoint, and the exit code."""
        log.error("%s", one_line(f"{problem}{package.behind_a_refusal(manifest)}"))
        if memory_limit is not None:
            memory_limit.release()
        return 3

    # Flags are checked before minutes of loading are spent on a typo: the
    # KV policy, the batch, the template file, the draft flag, the defaults
    # the flags set, the access policy, the origin list, and the port.
    try:
        kv_told = kv_policy_from_args(args)
        decode = None if args.decode_concurrency == "auto" else args.decode_concurrency
        is_exact = args.exact_verify == "on"
        rows = batch_rows(decode, args.prompt_concurrency, is_exact)
        limits_of_the_environment()
        template = chat_template_from_args(args)
        check_speculative_flags(args)
        check_idle_flags(args, kv_told)
        RequestDefaults.resolve(None, flags=default_flags(args))
        access = Access.resolve(
            args.host, args.api_key, args.skip_api_key, args.allowed_hosts
        )
        check_allowed_origins(args.allowed_origins)
        probe_port(args.host, args.port)
        if args.prompt_cache_dir:
            prepare_prompt_cache_dir(args.prompt_cache_dir)
        limit = args.max_memory_bytes
        memory_limit = None if limit is None else MemoryLimit(limit)
    except (StartupError, ValueError, OSError) as e:
        return refuse(e)
    if rows != (defaults := batch_rows(None, None)):
        log.info(
            "batching: decode concurrency %d (%s; default %d), prompt concurrency %d "
            "(default %d)",
            rows[0],
            why_so_many(rows[0], decode is not None, is_exact),
            defaults[0],
            rows[1],
            defaults[1],
        )
    if access.mode != "loopback":
        log.warning(
            "listening on %s, reachable from other machines: access %s, hosts %s",
            args.host,
            "by key" if access.mode == "key" else "open (--skip-api-key)",
            ", ".join(access.hosts),
        )
        if access.wildcard and not args.allowed_hosts:
            log.warning(
                "a wildcard bind answers only to localhost and the bind address "
                "in the Host header; name the machine with --allowed-hosts"
            )
    log.info("loading %s", args.model)
    trust_remote_code = args.trust_remote_code
    # What the files without the weights can refuse, they refuse here: the
    # weights take minutes to fetch and to read.
    try:
        # Only config.json: a refused flag stops the start before the download.
        config_folder, hub_error = fetch_config(args.model)
        # First whether this mlx-beam is new enough: an older one would blame the
        # model or a flag.
        manifest = package.read_manifest(
            fetch_manifest(args.model, config_folder, error=hub_error)
        )
        doubts = []
        if manifest is not None:
            log.info("package: %s", package.describe_version(manifest))
            doubts = package.doubts(manifest)
        for doubt in doubts:
            log.warning("package: %s", doubt)
        choices = package.choices(manifest)
        renderer.check_flags(config_folder, template)
        check_template_args(renderer.native_format(config_folder), args)
        table_place = choose_table_place(args, choices, config_folder)
        # The format, the weights, the tokenizer and the table come from the
        # commit whose config.json was checked: the name can move meanwhile.
        folder = fetch_without_weights(
            args.model, config_folder, runs_code=trust_remote_code, error=hub_error
        )
        # The size of the vocabulary is known later, with the model.
        package.check_end_tokens(folder, None)
        check_kernels_coverage(folder, args)
        rendering = renderer.choose(folder, template)
        if rendering.format.is_built_in and trust_remote_code:
            # The family's format and model are the engine's own code.
            log.info(
                "--trust-remote-code has no effect on this checkpoint: its "
                "format is built in and none of its code runs"
            )
            trust_remote_code = False
        check_quantization(folder)
        bare_model = model_without_weights(folder, trust_remote_code)
        family = families.by_model_type(read_config(folder).get("model_type"))
        policy = choose_kv_policy(
            args,
            kv_told,
            folder,
            check=lambda policy: bare_model is None
            or check_caches(bare_model, policy, drafts=False),
            family=family,
            choices=choices,
            log=log,
        )
        hint_at_kv_profile(args, folder, log)
        is_kv_known = bare_model is not None and check_model_flags(
            args, bare_model, policy
        )
        if args.draft_model:
            try:
                bundled_head_names(folder)
            except (OSError, ValueError) as e:
                raise StartupError(f"--draft-model {args.draft_model}: {e}") from e
        decode_buffer = choices.make(
            "decode_buffer",
            MLX,
            package=choices.take("decode_buffer"),
            family=family and family.decode_buffer,
            read=read_limits,
        )
        packaged = None if manifest is None else package.describe(manifest, choices)
    except (OSError, ValueError, RecursionError) as e:
        return refuse(e)
    if packaged is not None:
        for missed in packaged["not_used"][len(doubts) :]:
            log.warning("package: %s", missed)
    if rendering.note:
        log.info("template: %s", rendering.note)
    # Handed to the tokenizer at load: the tool markers, the reasoning
    # switch and a `<think>` the vocabulary lacks are read from the template
    # that will actually render. Custom tokenizer code needs the same
    # consent the model's does; without a word transformers asks on the terminal.
    tokenizer_config = {"trust_remote_code": trust_remote_code}
    if template:
        tokenizer_config["chat_template"] = template
    tokenizer_config.update(rendering.tokenizer_kwargs)
    try:
        check_tokenizer_names(folder)
        tokenizer = load_tokenizer(
            folder,
            tokenizer_config,
            eos_token_ids=read_config(folder).get("eos_token_id"),
        )
    # The libraries raise anything on a file of another shape.
    except Exception as e:  # noqa: BLE001
        reason = reason_of(e, folder, TOKENIZER_FILES)
        if not trust_remote_code and "trust_remote_code=True" in reason:
            reason = (
                "the checkpoint builds it with its own code, and that does not run "
                "without --trust-remote-code; pass the flag if you trust the checkpoint"
            )
        return refuse(f"tokenizer: {reason}")
    template_source = "flag" if template else "model"
    if rendering.format.is_built_in:
        log.info(
            "template: the Qwen4 format is built in, vocabulary from %s; "
            "tool calls parsed by %s",
            tokenizer.vocabulary_source,
            tokenizer.tool_parser_type,
        )
    if rendering.format.finds_parser_in_vocabulary:
        from mlx_beam.api.reasoning import effort_capability
        from mlx_beam.chat_formats.mistral_common import (
            install_tool_parser,
            use_think_marks,
        )

        if getattr(tokenizer, "thinks_by_prompt", False):
            # Without that system prompt the model does not think.
            tokenizer._thinking_switch = "template"
            use_think_marks(tokenizer)
        elif effort_capability(tokenizer).source == "renderer":
            use_think_marks(tokenizer)
        template_source = rendering.name
        parser = install_tool_parser(tokenizer)
        log.info(
            "template: mistral-common renders the prompt; tool calls %s",
            f"parsed by {parser}" if parser else "not in the vocabulary",
        )
        maker_prompt = getattr(tokenizer, "maker_prompt", None)
        if maker_prompt is not None and maker_prompt.source:
            log.info(
                "template: a chat without a system prompt gets the one of the %s%s",
                maker_prompt.source,
                (
                    ", and the model thinks by it. A chat with one that asks for "
                    "thinking gets it behind its own"
                    if tokenizer.thinks_by_prompt
                    else ""
                ),
            )
    on_lines = getattr(tokenizer, "tool_values_on_lines", None)
    if on_lines is not None:
        log.info(
            "tool calls: parsed by %s, values %s",
            tokenizer.tool_parser_type,
            "on lines of their own" if on_lines else "right between the tags",
        )
    if args.use_default_chat_template and tokenizer.has_chat_template:
        log.info("no effect here: --use-default-chat-template: this model has one")
    elif args.use_default_chat_template:
        tokenizer.chat_template = DEFAULT_CHAT_TEMPLATE
        tokenizer.has_chat_template = True
        template_source = "default"
    log_template_edits(tokenizer, log, template_source)
    max_context = args.max_context
    try:
        check_own_settings(tokenizer, args)
        check_template_flags(args, tokenizer)
        defaults = RequestDefaults.resolve(folder, flags=default_flags(args))
        limits = unlimited = None
        if bare_model is not None:
            limits = Engine(
                bare_model,
                max_context=max_context,
                max_prompt_tokens=args.max_prompt_tokens,
            )
            unlimited = Engine(bare_model)
            # Cut to the model's own here, with the warning.
            max_context = limits.max_context
            package.check_end_tokens(folder, limits.vocab_size)
        check_default_thinking(tokenizer, defaults)
        check_default_request(tokenizer, defaults, limits, unlimited)
    except StartupError as e:
        return refuse(e)
    except ValueError as e:
        # A value out of range in the model's generation_config.json, or one
        # that this model refuses on every request.
        return refuse(f"request defaults: {e}")
    for idle in idle_on_this_model(args, tokenizer):
        log.info("no effect here: %s", idle)
    if getattr(tokenizer, "has_thinking", False):
        try:
            # Read once here, not at the first request with a budget.
            utf8_table(tokenizer)
        except ValueError as e:
            return refuse(f"reasoning budget: {e}")
    try:
        model_path = fetch_weights(
            args.model,
            folder,
            bare_model=bare_model,
            drafts=bool(args.draft_model),
            error=hub_error,
        )
    except (OSError, ValueError) as e:
        return refuse(e)
    import mlx.core as mx

    # Reads the weights of every part: one that has no room ends the start before that.
    read = mx.eval if memory_limit is None else memory_limit.load
    loaded_head = None
    if args.draft_model and bare_model is not None:
        try:
            # The head is small, and whatever is wrong with it shows here.
            loaded_head = load_bundled_head(bare_model, model_path, read)
        # RuntimeError: a file that is no safetensors, or not all of it.
        except (OSError, KeyError, RuntimeError, ValueError) as e:
            return refuse(f"--draft-model {args.draft_model}: {e}")

    from mlx_beam.choice import Choice
    from mlx_beam.engine import ngram_table
    from mlx_beam.engine.records import ReadError

    streamed = {}
    while True:
        is_on_disk = table_place is not None and table_place.value == SSD
        # Lazy, so the table is replaced, and the size of all known, before anything
        # of it is read.
        is_lazy = is_on_disk or memory_limit is not None
        try:
            model, _ = load_model(
                model_path, lazy=is_lazy, trust_remote_code=trust_remote_code
            )
            if is_on_disk:
                try:
                    stream = ngram_table.stream_tables(model, model_path)
                except (OSError, ValueError, ReadError) as e:
                    if table_place.source != "manifest":
                        return refuse(f"--ngram-table {SSD}: {e}")
                    missed = one_line(f"ngram_table: {e}")
                    packaged["not_used"].append(missed)
                    log.warning("package: %s", missed)
                    table_place = Choice(RAM, "default")
                    del model
                    continue
                streamed["ngram_table"] = stream
            if is_lazy:
                read(model.parameters())
        except Exception as e:  # noqa: BLE001 - told apart by the files
            missing = missing_shards(model_path)
            known = isinstance(e, (OSError, RuntimeError, ValueError))
            if not missing and not known:
                raise
            absent = f"{', '.join(missing)} is not there; " if missing else ""
            reason = f"{absent}{e if known else repr(e)}"
            return refuse(f"--model {args.model}: the weights do not load: {reason}")
        break
    if table_place is not None and not (streamed or ngram_table.has_table(model)):
        table_place = None  # A model of the family can go without.
    if table_place is not None:
        log.info("n-gram table: %s (%s)", table_place.value, table_place.source)
    elif args.ngram_table == RAM:
        log.info("no effect here: --ngram-table: this model has no n-gram table")
    if streamed:
        log_streamed_table(streamed["ngram_table"].describe(), log)
    if policy.names_layers and not is_kv_known:
        # The same choice again, by what the loaded model carries.
        late = Choices()
        try:
            policy = choose_kv_policy(
                args,
                kv_told,
                folder,
                check=lambda policy: check_loaded(model, policy),
                family=family,
                choices=late,
                log=log,
            )
        except StartupError as e:
            return refuse(e)
        for missed in map(one_line, late.missed):
            if missed not in packaged["not_used"]:
                packaged["not_used"].append(missed)
                log.warning("package: %s", missed)
    try:
        proposer = proposer_from_args(args, model, model_path, log, loaded_head, read)
    except (OSError, KeyError, RuntimeError, ValueError) as e:
        return refuse(f"--draft-model {args.draft_model}: {e}")
    # A separate package may serve this checkpoint's images (entry point
    # group mlx_beam.modalities); without one the core is text only. Loaded
    # before the engine: the store's identity names the frontend.
    try:
        frontend, vision_refused = modalities.load_frontend(
            model,
            model_path,
            json.loads((model_path / "config.json").read_text()),
            tokenizer,
            trust_remote_code=trust_remote_code,
            read=read,
        )
    except LimitTooLow as e:
        return refuse(
            f"the image part: {e}; take a higher limit, or uninstall the package for "
            "images, without which the start goes on for text alone"
        )
    identity = None
    if args.prompt_cache_dir:
        try:
            identity = cache_identity(model_path, frontend, proposer)
        except (StartupError, OSError) as e:
            return refuse(f"--prompt-cache-dir {args.prompt_cache_dir}: {e}")
    engine = Engine(
        model,
        model_key=args.model,
        kv_policy=policy,
        decode_concurrency=decode,
        prompt_concurrency=args.prompt_concurrency,
        prefill_step_size=args.prefill_step_size,
        prefill_slice=args.prefill_slice,
        decode_share=args.decode_share,
        decode_buffer=decode_buffer,
        prompt_cache_size=args.prompt_cache_size,
        prompt_cache_bytes=args.prompt_cache_bytes or None,
        max_context=max_context,
        max_prompt_tokens=args.max_prompt_tokens,
        max_queued=args.max_queued,
        proposer=proposer,
        exact_verify=args.exact_verify,
        max_draft_tokens=args.max_draft_tokens,
        prompt_cache_dir=args.prompt_cache_dir or None,
        prompt_cache_save_seconds=args.prompt_cache_save_seconds,
        prompt_cache_disk_bytes=args.prompt_cache_disk_bytes,
        cache_identity=identity,
        streamed=streamed or None,
        ngram_table=table_place,
        memory_limit=memory_limit,
    )
    if args.lookup and proposer is not None:
        # A prompt of zeros the warm-up's lookup rows find their copy in.
        engine.warmup_tokens = [0] * (args.min_lookup_match + 1)
    try:
        engine.start()
    except EngineDead as e:
        return refuse(e)
    if engine.speculator is not None:
        log.info("speculative: %s", engine.speculator.describe()["proposer"])
    served = Served(
        engine,
        tokenizer,
        args.model_alias or args.model,
        reasoning_field=args.reasoning_field,
        defaults=defaults,
        allowed_origins=args.allowed_origins,
        access=access,
        chat_template_source=template_source,
        frontend=frontend,
        vision_refused=vision_refused,
        package=packaged,
    )
    health = served.health()
    applied = health["kv"]["applied"] or []
    quantized = sum(1 for c in applied if "bits" in c)
    log.info(
        "ready: %d layers, %d with quantized KV (%s), batching %s, capabilities %s, "
        "reasoning field %s, wired limit %s",
        len(applied),
        quantized,
        policy.describe(),
        health["batching"],
        health["capabilities"],
        args.reasoning_field,
        health["wired_limit"],
    )
    thinking = health["reasoning"].get("default")
    if thinking and thinking["value"]:
        log.info(
            "thinking: %s (%s) unless a request says otherwise",
            thinking["value"],
            thinking["source"],
        )
    log.info(
        "defaults: %s",
        ", ".join(
            f"{k}={v['value']} ({v['source']})"
            for k, v in health["api"]["defaults"].items()
        ),
    )
    try:
        run_server(served, args.host, args.port)
    finally:
        engine.stop()
    return 0


if __name__ == "__main__":
    sys.exit(main())

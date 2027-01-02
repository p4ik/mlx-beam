# Copyright © 2023 Apple Inc.

import argparse
import contextlib
import copy
import functools
import itertools
import json
import sys
import time
from collections import deque
from dataclasses import asdict, dataclass
from typing import (
    Any,
    Callable,
    Generator,
    List,
    Literal,
    Optional,
    Sequence,
    Tuple,
    Union,
    get_args,
)

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx.utils import tree_flatten, tree_map, tree_reduce
from transformers import PreTrainedTokenizer

from .generate_utils import BatchCounters, BatchCountersSnapshot, BatchStats
from .models.cache import (
    BatchKVCache,
    BatchRotatingKVCache,
    CacheList,
    QuantizedKVCache,
    TokenBuffer,
    can_trim_prompt_cache,
    load_prompt_cache,
    make_prompt_cache,
    trim_prompt_cache,
)
from .processors import load_processor
from .sample_utils import LogitsProcessor, Sampler, greedy_sampler, make_sampler
from .tokenizer_utils import TokenizerWrapper
from .utils import (
    does_model_support_input_embeddings,
    load,
    maybe_set_recommended_wired_limit,
)

DEFAULT_PROMPT = "hello"
DEFAULT_MAX_TOKENS = 100
DEFAULT_TEMP = 0.0
DEFAULT_TOP_P = 1.0
DEFAULT_MIN_P = 0.0
DEFAULT_TOP_K = 0
DEFAULT_XTC_PROBABILITY = 0.0
DEFAULT_XTC_THRESHOLD = 0.1
DEFAULT_MIN_TOKENS_TO_KEEP = 1
DEFAULT_SEED = None
DEFAULT_MODEL = "mlx-community/Llama-3.2-3B-Instruct-4bit"
DEFAULT_QUANTIZED_KV_START = 5000
DEFAULT_PREFILL_STEP_SIZE = 2048


def str2bool(string):
    return string.lower() not in ["false", "f"]


def setup_arg_parser():
    """Set up and return the argument parser."""
    parser = argparse.ArgumentParser(description="LLM inference script")
    parser.add_argument(
        "--model",
        type=str,
        help=(
            "The path to the local model directory or Hugging Face repo. "
            f"If no model is specified, then {DEFAULT_MODEL} is used."
        ),
        default=None,
    )
    parser.add_argument(
        "--trust-remote-code",
        action="store_true",
        help="Enable trusting remote code for tokenizer",
    )
    parser.add_argument(
        "--adapter-path",
        type=str,
        help="Optional path for the trained adapter weights and config.",
    )
    parser.add_argument(
        "--extra-eos-token",
        type=str,
        default=(),
        nargs="+",
        help="Add tokens in the list of eos tokens that stop generation.",
    )
    parser.add_argument(
        "--system-prompt",
        default=None,
        help="System prompt to be used for the chat template",
    )
    parser.add_argument(
        "--prompt",
        "-p",
        default=DEFAULT_PROMPT,
        help="Message to be processed by the model ('-' reads from stdin)",
    )
    parser.add_argument(
        "--image",
        type=str,
        default=(),
        nargs="+",
        help="Image files for the image placeholders of the prompt, in order.",
    )
    parser.add_argument(
        "--prefill-response",
        default=None,
        help="Prefill response to be used for the chat template",
    )
    parser.add_argument(
        "--max-tokens",
        "-m",
        type=int,
        default=DEFAULT_MAX_TOKENS,
        help="Maximum number of tokens to generate",
    )
    parser.add_argument(
        "--temp", type=float, default=DEFAULT_TEMP, help="Sampling temperature"
    )
    parser.add_argument(
        "--top-p", type=float, default=DEFAULT_TOP_P, help="Sampling top-p"
    )
    parser.add_argument(
        "--min-p", type=float, default=DEFAULT_MIN_P, help="Sampling min-p"
    )
    parser.add_argument(
        "--top-k", type=int, default=DEFAULT_TOP_K, help="Sampling top-k"
    )
    parser.add_argument(
        "--xtc-probability",
        type=float,
        default=DEFAULT_XTC_PROBABILITY,
        help="Probability of XTC sampling to happen each next token",
    )
    parser.add_argument(
        "--xtc-threshold",
        type=float,
        default=DEFAULT_XTC_THRESHOLD,
        help="Threshold the probs of each next token candidate to be sampled by XTC",
    )
    parser.add_argument(
        "--min-tokens-to-keep",
        type=int,
        default=DEFAULT_MIN_TOKENS_TO_KEEP,
        help="Minimum tokens to keep for min-p sampling.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help="PRNG seed",
    )
    parser.add_argument(
        "--ignore-chat-template",
        action="store_true",
        help="Use the raw prompt without the tokenizer's chat template.",
    )
    parser.add_argument(
        "--use-default-chat-template",
        action="store_true",
        help="Use the default chat template",
    )
    parser.add_argument(
        "--chat-template-config",
        help="Additional config for `apply_chat_template`. Should be a dictionary of"
        " string keys to values represented as a JSON decodable string.",
        default=None,
    )
    parser.add_argument(
        "--verbose",
        type=str2bool,
        default=True,
        help="Log verbose output when 'True' or 'T' or only print the response when 'False' or 'F'",
    )
    parser.add_argument(
        "--max-kv-size",
        type=int,
        help="Set the maximum key-value cache size",
        default=None,
    )
    parser.add_argument(
        "--prefill-step-size",
        type=int,
        default=DEFAULT_PREFILL_STEP_SIZE,
        help="Number of prompt tokens to process at a time. Smaller values "
        f"lower peak memory during prefill (default: {DEFAULT_PREFILL_STEP_SIZE})",
    )
    parser.add_argument(
        "--prompt-cache-file",
        type=str,
        default=None,
        help="A file containing saved KV caches to avoid recomputing them",
    )
    parser.add_argument(
        "--quantize-activations",
        "-qa",
        action="store_true",
        help="Quantize activations using the same quantization config as the corresponding layer.",
    )
    parser.add_argument(
        "--kv-bits",
        type=int,
        help="Number of bits for KV cache quantization. Defaults to no quantization.",
        default=None,
    )
    parser.add_argument(
        "--kv-group-size",
        type=int,
        help="Group size for KV cache quantization.",
        default=64,
    )
    parser.add_argument(
        "--quantized-kv-start",
        help="When --kv-bits is set, start quantizing the KV cache "
        "from this step onwards.",
        type=int,
        default=DEFAULT_QUANTIZED_KV_START,
    )
    parser.add_argument(
        "--draft-model",
        type=str,
        help="A model to be used for speculative decoding.",
        default=None,
    )
    parser.add_argument(
        "--num-draft-tokens",
        type=int,
        help="Number of tokens to draft when using speculative decoding.",
        default=3,
    )
    return parser


# A stream on the default device just for generation
generation_stream = mx.new_thread_local_stream(mx.default_device())


@contextlib.contextmanager
def wired_limit(model: nn.Module, streams: Optional[List[mx.Stream]] = None):
    """
    A context manager to temporarily change the wired limit.

    Note, the wired limit should not be changed during an async eval.  If an
    async eval could be running pass in the streams to synchronize with prior
    to exiting the context manager.
    """
    old_limit = maybe_set_recommended_wired_limit()
    if old_limit is None:
        yield
        return

    model_bytes = tree_reduce(
        lambda acc, x: acc + x.nbytes if isinstance(x, mx.array) else acc, model, 0
    )
    max_rec_size = mx.device_info()["max_recommended_working_set_size"]
    if model_bytes > 0.9 * max_rec_size:
        model_mb = model_bytes // 2**20
        max_rec_mb = max_rec_size // 2**20
        print(
            f"[WARNING] Generating with a model that requires {model_mb} MB "
            f"which is close to the maximum recommended size of {max_rec_mb} "
            "MB. This can be slow. See the documentation for possible work-arounds: "
            "https://github.com/ml-explore/mlx-lm/tree/main#large-models"
        )
    try:
        yield
    finally:
        if streams is not None:
            for s in streams:
                mx.synchronize(s)
        else:
            mx.synchronize()
        mx.set_wired_limit(old_limit)


@dataclass
class GenerationResponse:
    """
    The output of :func:`stream_generate`.

    Args:
        text (str): The next segment of decoded text. This can be an empty string.
        token (int): The next token.
        from_draft (bool): Whether the token was generated by the draft model.
        logprobs (mx.array): A vector of log probabilities.
        prompt_tokens (int): The number of tokens in the prompt.
        prompt_tps (float): The prompt processing tokens-per-second.
        generation_tokens (int): The number of generated tokens.
        generation_tps (float): The tokens-per-second for generation.
        peak_memory (float): The peak memory used so far in GB.
        finish_reason (str): The reason the response is being sent: "length", "stop" or `None`
    """

    text: str
    token: int
    logprobs: mx.array
    from_draft: bool
    prompt_tokens: int
    prompt_tps: float
    generation_tokens: int
    generation_tps: float
    peak_memory: float
    finish_reason: Optional[str] = None


def maybe_quantize_kv_cache(prompt_cache, quantized_kv_start, kv_group_size, kv_bits):
    if kv_bits is None:
        return
    for e, c in enumerate(prompt_cache):
        if hasattr(c, "to_quantized") and c.offset >= quantized_kv_start:
            prompt_cache[e] = c.to_quantized(group_size=kv_group_size, bits=kv_bits)


def generate_step(
    prompt: mx.array,
    model: nn.Module,
    stream: mx.Stream | mx.ThreadLocalStream = generation_stream,
    *,
    max_tokens: int = 256,
    sampler: Optional[Sampler] = None,
    logits_processors: Optional[List[LogitsProcessor]] = None,
    max_kv_size: Optional[int] = None,
    prompt_cache: Optional[Any] = None,
    prefill_step_size: int = 2048,
    kv_bits: Optional[int] = None,
    kv_group_size: int = 64,
    quantized_kv_start: int = DEFAULT_QUANTIZED_KV_START,
    prompt_progress_callback: Optional[Callable[[int, int], None]] = None,
    input_embeddings: Optional[mx.array] = None,
) -> Generator[Tuple[mx.array, mx.array], None, None]:
    """
    A generator producing token ids based on the given prompt from the model.

    Args:
        prompt (mx.array): The input prompt.
        model (nn.Module): The model to use for generation.
        max_tokens (int): The maximum number of tokens. Use``-1`` for an infinite
          generator. Default: ``256``.
        sampler (Sampler, optional): A sampler for sampling a
          token from a vector of log probabilities. Default: ``None``.
        logits_processors (List[LogitsProcessor], optional):
          A list of functions that take tokens and logits and return the processed
          logits. Default: ``None``.
        max_kv_size (int, optional): Maximum size of the key-value cache. Old
          entries (except the first 4 tokens) will be overwritten.
        prompt_cache (List[Any], optional): A pre-computed prompt cache. Note, if
          provided, the cache will be updated in place.
        prefill_step_size (int): Step size for processing the prompt.
        kv_bits (int, optional): Number of bits to use for KV cache quantization.
          None implies no cache quantization. Default: ``None``.
        kv_group_size (int): Group size for KV cache quantization. Default: ``64``.
        quantized_kv_start (int): Step to begin using a quantized KV cache.
           when ``kv_bits`` is non-None. Default: ``5000``.
        prompt_progress_callback (Callable[[int, int], None]): A call-back which takes the
           prompt tokens processed so far and the total number of prompt tokens.
        input_embeddings (mx.array, optional): Input embeddings to use instead of or in
          conjunction with prompt tokens. Default: ``None``.

    Yields:
        Tuple[mx.array, mx.array]: One token and a vector of log probabilities.
    """
    if input_embeddings is not None:
        if not does_model_support_input_embeddings(model):
            raise ValueError("Model does not support input embeddings.")
        elif len(prompt) > 0 and len(prompt) != len(input_embeddings):
            raise ValueError(
                f"When providing input_embeddings, their sequence length ({len(input_embeddings)}) "
                f"must match the sequence length of the prompt ({len(prompt)}), or the "
                "prompt must be empty."
            )
    elif len(prompt) == 0:
        raise ValueError(
            "Either input_embeddings or prompt (or both) must be provided."
        )

    tokens = None

    # Create the KV cache for generation
    if prompt_cache is None:
        prompt_cache = make_prompt_cache(
            model,
            max_kv_size=max_kv_size,
        )

    prompt_progress_callback = prompt_progress_callback or (lambda *_: None)

    quantize_cache_fn = functools.partial(
        maybe_quantize_kv_cache,
        quantized_kv_start=quantized_kv_start,
        kv_group_size=kv_group_size,
        kv_bits=kv_bits,
    )

    sampler = sampler or greedy_sampler

    def _model_call(input_tokens: mx.array, input_embeddings: Optional[mx.array]):
        if input_embeddings is not None:
            return model(
                input_tokens, cache=prompt_cache, input_embeddings=input_embeddings
            )
        else:
            return model(input_tokens, cache=prompt_cache)

    def _step(input_tokens: mx.array, input_embeddings: Optional[mx.array] = None):
        nonlocal tokens

        with mx.stream(stream):
            logits = _model_call(
                input_tokens=input_tokens[None],
                input_embeddings=(
                    input_embeddings[None] if input_embeddings is not None else None
                ),
            )

            logits = logits[:, -1, :]

            if logits_processors and len(input_tokens) > 0:
                tokens = (
                    mx.concat([tokens, input_tokens])
                    if tokens is not None
                    else input_tokens
                )
                for processor in logits_processors:
                    logits = processor(tokens, logits)

            quantize_cache_fn(prompt_cache)

            logprobs = logits - mx.logsumexp(logits, keepdims=True)
            sampled = sampler(logprobs)
            return sampled, logprobs.squeeze(0)

    with mx.stream(stream):
        total_prompt_tokens = (
            len(input_embeddings) if input_embeddings is not None else len(prompt)
        )
        prompt_processed_tokens = 0
        prompt_progress_callback(prompt_processed_tokens, total_prompt_tokens)
        while total_prompt_tokens - prompt_processed_tokens > 1:
            remaining = (total_prompt_tokens - prompt_processed_tokens) - 1
            n_to_process = min(prefill_step_size, remaining)
            processed = prompt[:n_to_process]
            _model_call(
                input_tokens=processed[None],
                input_embeddings=(
                    input_embeddings[:n_to_process][None]
                    if input_embeddings is not None
                    else None
                ),
            )
            quantize_cache_fn(prompt_cache)
            mx.eval([c.state for c in prompt_cache])
            if logits_processors and len(processed) > 0:
                tokens = (
                    mx.concat([tokens, processed]) if tokens is not None else processed
                )
            prompt_processed_tokens += n_to_process
            prompt_progress_callback(prompt_processed_tokens, total_prompt_tokens)
            prompt = prompt[n_to_process:]
            input_embeddings = (
                input_embeddings[n_to_process:]
                if input_embeddings is not None
                else input_embeddings
            )
            mx.clear_cache()

        y, logprobs = _step(input_tokens=prompt, input_embeddings=input_embeddings)
        mx.async_eval(y, logprobs)

        n = 0
        while True:
            if n != max_tokens:
                next_y, next_logprobs = _step(y)
                mx.async_eval(next_y, next_logprobs)
            if n == 0:
                mx.eval(y)
                prompt_progress_callback(total_prompt_tokens, total_prompt_tokens)
            if n == max_tokens:
                break
            yield y.item(), logprobs
            if n % 256 == 0:
                mx.clear_cache()
            y, logprobs = next_y, next_logprobs
            n += 1


def speculative_generate_step(
    prompt: mx.array,
    model: nn.Module,
    draft_model: nn.Module,
    stream: mx.Stream | mx.ThreadLocalStream = generation_stream,
    *,
    num_draft_tokens: int = 2,
    max_tokens: int = 256,
    sampler: Optional[Sampler] = None,
    logits_processors: Optional[List[LogitsProcessor]] = None,
    prompt_cache: Optional[Any] = None,
    prefill_step_size: int = 512,
    kv_bits: Optional[int] = None,
    kv_group_size: int = 64,
    quantized_kv_start: int = DEFAULT_QUANTIZED_KV_START,
) -> Generator[Tuple[mx.array, mx.array, bool], None, None]:
    """
    A generator producing token ids based on the given prompt from the model.

    Args:
        prompt (mx.array): The input prompt.
        model (nn.Module): The model to use for generation.
        draft_model (nn.Module): The draft model for speculative decoding.
        num_draft_tokens (int, optional): The number of draft tokens for
          speculative decoding. Default: ``2``.
        max_tokens (int): The maximum number of tokens. Use``-1`` for an infinite
          generator. Default: ``256``.
        sampler (Sampler, optional): A sampler for sampling a
          token from a vector of log probabilities. Default: ``None``.
        logits_processors (List[LogitsProcessor], optional):
          A list of functions that take tokens and logits and return the processed
          logits. Default: ``None``.
        prompt_cache (List[Any], optional): A pre-computed prompt cache. Note, if
          provided, the cache will be updated in place. The cache must be trimmable.
        prefill_step_size (int): Step size for processing the prompt.
        kv_bits (int, optional): Number of bits to use for KV cache quantization.
          None implies no cache quantization. Default: ``None``.
        kv_group_size (int): Group size for KV cache quantization. Default: ``64``.
        quantized_kv_start (int): Step to begin using a quantized KV cache.
           when ``kv_bits`` is non-None. Default: ``5000``.

    Yields:
        Tuple[mx.array, mx.array, bool]: One token, a vector of log probabilities,
          and a bool indicating if the token was generated by the draft model
    """

    y = prompt.astype(mx.uint32)
    prev_tokens = y[:-1] if logits_processors else None

    # Create the KV cache for generation
    if prompt_cache is None:
        model_cache = make_prompt_cache(model)
        draft_cache = make_prompt_cache(draft_model)
    else:
        model_cache = prompt_cache[: len(model.layers)]
        draft_cache = prompt_cache[len(model.layers) :]

    if not can_trim_prompt_cache(model_cache):
        types = {type(c).__name__ for c in model_cache if not c.is_trimmable()}
        raise ValueError(
            f"Speculative decoding requires a trimmable prompt cache " f"(got {types})."
        )

    sampler = sampler or greedy_sampler

    quantize_cache_fn = functools.partial(
        maybe_quantize_kv_cache,
        quantized_kv_start=quantized_kv_start,
        kv_group_size=kv_group_size,
        kv_bits=kv_bits,
    )

    def _process_and_sample(tokens, logits):
        if logits_processors:
            for processor in logits_processors:
                logits = processor(tokens, logits)

        logprobs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        y = sampler(logprobs)
        return y, logprobs

    def _step(model, cache, y, n_predict=1):
        logits = model(y[None], cache=cache)
        logits = logits[:, -n_predict:, :]

        quantize_cache_fn(cache)
        if logits_processors:
            nonlocal prev_tokens
            out_y, out_logprobs = [], []
            if n_predict > 1:
                y = y[: -(n_predict - 1)]
            for i in range(n_predict):
                prev_tokens = (
                    mx.concatenate([prev_tokens, y]) if prev_tokens is not None else y
                )
                y, logprobs = _process_and_sample(prev_tokens, logits[:, i, :])
                out_y.append(y)
                out_logprobs.append(logprobs)
            return mx.concatenate(out_y, axis=0), mx.concatenate(out_logprobs, axis=0)
        else:
            return _process_and_sample(None, logits.squeeze(0))

    def _prefill(model, cache, y):
        while y.size > 1:
            n_to_process = min(prefill_step_size, y.size - 1)
            model(y[:n_to_process][None], cache=cache)
            quantize_cache_fn(cache)
            mx.eval([c.state for c in cache])
            y = y[n_to_process:]
            mx.clear_cache()
        return y

    def _rewind_cache(num_draft, num_accept):
        trim_prompt_cache(model_cache, num_draft - num_accept)
        trim_prompt_cache(draft_cache, max(num_draft - num_accept - 1, 0))

    def _draft_generate(y, num_draft):
        if num_draft == 0:
            return mx.array([], mx.uint32)
        ys = []
        for _ in range(num_draft):
            y, _ = _step(draft_model, draft_cache, y)
            mx.async_eval(y)
            ys.append(y)
        return mx.concatenate(ys)

    with mx.stream(stream):
        draft_y = _prefill(draft_model, draft_cache, y)
        y = _prefill(model, model_cache, y)

        ntoks = 0
        # Set these so the finally block doesn't raise
        num_draft = 0
        n = 0
        try:
            while True:
                num_draft = min(max_tokens - ntoks, num_draft_tokens)
                draft_tokens = _draft_generate(draft_y, num_draft)
                if prev_tokens is not None:
                    prev_tokens = prev_tokens[
                        : prev_tokens.size - y.size - num_draft + 1
                    ]
                y = mx.concatenate([y, draft_tokens])
                tokens, logprobs = _step(model, model_cache, y, num_draft + 1)
                mx.eval(tokens, draft_tokens)
                draft_tokens = draft_tokens.tolist()
                tokens = tokens.tolist()
                n = 0
                while n < num_draft:
                    tn, dtn, lpn = tokens[n], draft_tokens[n], logprobs[n]
                    if tn != dtn:
                        break
                    n += 1
                    ntoks += 1
                    yield tn, lpn, True
                    if ntoks == max_tokens:
                        break
                if ntoks < max_tokens:
                    ntoks += 1
                    yield tokens[n], logprobs[n], False

                if ntoks == max_tokens:
                    break

                y = mx.array([tokens[n]], mx.uint32)
                draft_y = y

                # If we accepted all the draft tokens, include the last
                # draft token in the next draft step since it hasn't been
                # processed yet by the draft model
                if n == num_draft:
                    draft_y = mx.concatenate(
                        [mx.array(draft_tokens[-1:], mx.uint32), draft_y]
                    )

                if prev_tokens is not None and num_draft > 0:
                    prev_tokens = prev_tokens[: -max(num_draft - n, 1)]
                _rewind_cache(num_draft, n)
        finally:
            _rewind_cache(num_draft, n)


def stream_generate(
    model: nn.Module,
    tokenizer: Union[PreTrainedTokenizer, TokenizerWrapper],
    prompt: Union[str, mx.array, List[int]],
    max_tokens: int = 256,
    draft_model: Optional[nn.Module] = None,
    stream: mx.Stream | mx.ThreadLocalStream = generation_stream,
    **kwargs,
) -> Generator[GenerationResponse, None, None]:
    """
    A generator producing text based on the given prompt from the model.

    Args:
        model (nn.Module): The model to use for generation.
        tokenizer (PreTrainedTokenizer): The tokenizer.
        prompt (Union[str, mx.array, List[int]]): The input prompt string or
          integer tokens.
        max_tokens (int): The maximum number of tokens to generate.
          Default: ``256``.
        draft_model (Optional[nn.Module]): An optional draft model. If provided
          then speculative decoding is used. The draft model must use the same
          tokenizer as the main model. Default: ``None``.
        kwargs: The remaining options get passed to :func:`generate_step`.
          See :func:`generate_step` for more details.

    Yields:
        GenerationResponse: An instance containing the generated text segment and
            associated metadata. See :class:`GenerationResponse` for details.
    """
    if max_tokens == 0:
        raise ValueError(
            "Maximum number of tokens must be non-zero (use -1 for no limit)."
        )

    if not isinstance(tokenizer, TokenizerWrapper):
        tokenizer = TokenizerWrapper(tokenizer)

    if not isinstance(prompt, mx.array):
        if isinstance(prompt, str):
            # Try to infer if special tokens are needed
            add_special_tokens = tokenizer.bos_token is None or not prompt.startswith(
                tokenizer.bos_token
            )
            prompt = tokenizer.encode(prompt, add_special_tokens=add_special_tokens)
        prompt = mx.array(prompt)

    detokenizer = tokenizer.detokenizer

    kwargs["max_tokens"] = max_tokens

    if draft_model is None:
        kwargs.pop("num_draft_tokens", None)
        token_generator = generate_step(prompt, model, stream, **kwargs)
        # from_draft always false for non-speculative generation
        token_generator = (
            (token, logprobs, False) for token, logprobs in token_generator
        )
    else:
        kwargs.pop("max_kv_size", None)
        kwargs.pop("prompt_progress_callback", None)
        if kwargs.pop("input_embeddings", None) is not None:
            raise ValueError("Speculative decoding does not support input embeddings.")
        token_generator = speculative_generate_step(
            prompt, model, draft_model, stream, **kwargs
        )
    with wired_limit(model, [stream]):
        tic = time.perf_counter()
        for n, (token, logprobs, from_draft) in enumerate(token_generator):
            if n == 0:
                prompt_time = time.perf_counter() - tic
                prompt_tps = prompt.size / prompt_time
                tic = time.perf_counter()
            if token in tokenizer.eos_token_ids:
                break

            detokenizer.add_token(token)
            if (n + 1) == max_tokens:
                break

            yield GenerationResponse(
                text=detokenizer.last_segment,
                token=token,
                logprobs=logprobs,
                from_draft=from_draft,
                prompt_tokens=prompt.size,
                prompt_tps=prompt_tps,
                generation_tokens=n + 1,
                generation_tps=(n + 1) / (time.perf_counter() - tic),
                peak_memory=mx.get_peak_memory() / 1e9,
                finish_reason=None,
            )

        detokenizer.finalize()
        yield GenerationResponse(
            text=detokenizer.last_segment,
            token=token,
            logprobs=logprobs,
            from_draft=from_draft,
            prompt_tokens=prompt.size,
            prompt_tps=prompt_tps,
            generation_tokens=n + 1,
            generation_tps=(n + 1) / (time.perf_counter() - tic),
            peak_memory=mx.get_peak_memory() / 1e9,
            finish_reason="stop" if token in tokenizer.eos_token_ids else "length",
        )


def generate(
    model: nn.Module,
    tokenizer: Union[PreTrainedTokenizer, TokenizerWrapper],
    prompt: Union[str, List[int]],
    verbose: bool = False,
    **kwargs,
) -> str:
    """
    Generate a complete response from the model.

    Args:
       model (nn.Module): The language model.
       tokenizer (PreTrainedTokenizer): The tokenizer.
       prompt (Union[str, List[int]]): The input prompt string or integer tokens.
       verbose (bool): If ``True``, print tokens and timing information.
           Default: ``False``.
       kwargs: The remaining options get passed to :func:`stream_generate`.
          See :func:`stream_generate` for more details.
    """
    if verbose:
        print("=" * 10)

    text = ""
    for response in stream_generate(model, tokenizer, prompt, **kwargs):
        if verbose:
            print(response.text, end="", flush=True)
        text += response.text

    if verbose:
        print()
        print("=" * 10)
        if len(text) == 0:
            print("No text generated for this prompt")
            return
        print(
            f"Prompt: {response.prompt_tokens} tokens, "
            f"{response.prompt_tps:.3f} tokens-per-sec"
        )
        print(
            f"Generation: {response.generation_tokens} tokens, "
            f"{response.generation_tps:.3f} tokens-per-sec"
        )
        print(f"Peak memory: {response.peak_memory:.3f} GB")
    return text


def _right_pad_prompts(prompts, max_length=None):
    if max_length is None:
        max_length = max(len(p) for p in prompts)
    return mx.array([p + [0] * (max_length - len(p)) for p in prompts])


def _merge_caches(caches):
    batch_cache = []

    if not caches:
        return batch_cache

    for i in range(len(caches[0])):
        if hasattr(caches[0][i], "merge"):
            batch_cache.append(caches[0][i].merge([c[i] for c in caches]))
        else:
            raise ValueError(
                f"{type(caches[0][i])} does not yet support batching with history"
            )
    return batch_cache


def _is_read(segments):
    """Whether all of a row but its last token is read: it may decode."""
    return len(segments) == 1 and len(segments[0]) == 1


def _own_buffers(cache, tokens):
    """The keys and values of a batch cache in new buffers with room for `tokens`
    more, so that the next call writes into them: it would copy them all into
    larger ones, or where somebody else holds them too."""
    for leaf in getattr(cache, "caches", None) or (cache,):
        kv = getattr(leaf, "keys", None), getattr(leaf, "values", None)
        if kv[0] is None:
            continue
        if isinstance(leaf, BatchKVCache):
            end = leaf._idx
            room = -(end + tokens) // leaf.step * -leaf.step - end
            pads = [(0, 0), (0, 0), (0, room), (0, 0)]
            leaf.keys, leaf.values = tree_map(
                lambda a: mx.pad(a[..., :end, :], pads), kv
            )
        else:
            # A sliding window. MLX writes a product into the buffer of its
            # input where nobody else holds that.
            leaf.keys, leaf.values = tree_map(lambda a: a * 1, kv)


def _keep_windows(caches):
    """After a call: of a sliding window the cache keeps no more than that. The rest
    would go while the next call runs, which would seem to take less than it does."""
    leaves = [c for x in caches for c in (getattr(x, "caches", None) or (x,))]
    windows = [c for c in leaves if isinstance(c, BatchRotatingKVCache)]
    if any([c.keep_window() for c in windows]):
        mx.eval([c.state for c in windows])
        mx.clear_cache()


def _growth(caches, rows, has_windows=False):
    """What the buffers of `caches` take new in a call of so many tokens over all
    `rows`, as a function of them. A buffer without room for the call is copied into a
    longer one and goes when that is done. That of one layer counts here: what more of
    them take at a time, the valve learns from the calls. `has_windows`: sliding
    windows count too."""
    alike, kinds = {}, (BatchKVCache, BatchRotatingKVCache)[: 1 + has_windows]
    for cache in caches:
        for leaf in getattr(cache, "caches", None) or (cache,):
            # The others do not grow in steps: each of their calls takes alike.
            if isinstance(leaf, kinds) and leaf.keys is not None:
                arrays = [a for _, a in tree_flatten((leaf.keys, leaf.values))]
                size = sum(a.nbytes for a in arrays)
                length = arrays[0].shape[2]
                buffer = leaf._idx, length, leaf.step, float("inf")
                if isinstance(leaf, BatchRotatingKVCache):
                    buffer = leaf._offset, length, leaf.step, leaf.max_size
                total, largest = alike.get(buffer, (0, 0))
                alike[buffer] = total + size, max(largest, size)

    def grows(tokens):
        width, longer, old = -(-tokens // rows), 0, 0
        for (end, length, step, most), (total, largest) in alike.items():
            if end + width > length and length < most:
                # As `update_and_fetch` does it: whole steps behind the last token, or
                # behind the buffer where that token ends a step.
                kept = end if end % step else length
                new = min(kept + -(-width // step) * step, most)
                longer += total * (new - length) // length
                old = max(old, largest)
        return longer + old

    return grows


def _extend_cache(cache_a, cache_b):
    if not cache_a:
        return cache_b
    if not cache_b:
        return cache_a
    for ca, cb in zip(cache_a, cache_b):
        ca.extend(cb)
    return cache_a


def _normalize_samplers(samplers, *, n, fallback):
    """One concrete sampler per sequence."""
    if not samplers:
        return [fallback] * n
    return [fallback if s is None else s for s in samplers]


def _normalize_logits_processors(logits_processors, *, n):
    """One concrete tuple of processors per sequence."""
    if not logits_processors:
        return [() for _ in range(n)]
    return [tuple(lp) if lp else () for lp in logits_processors]


def _build_trie(sequences: Sequence[Any]) -> dict:
    """Build an Aho-Corasick trie from the provided sequences

    See https://en.wikipedia.org/wiki/Aho–Corasick_algorithm . Nodes keep their
    depth in ``__depth__``.
    """
    trie = {}
    for idx, seq in enumerate(sequences):
        node = trie
        try:
            for depth, tok in enumerate(seq, 1):
                node = node.setdefault(tok, {"__depth__": depth})
            if node is trie:
                # An empty pattern would make the root match every token.
                continue
            node["__match__"] = (tuple(seq), idx)
        except TypeError:
            node = node.setdefault(seq, {"__depth__": 1})
            node["__match__"] = ((seq,), idx)

    # BFS to set failure links and propagate matches.
    queue = deque()
    for key, child in trie.items():
        if key == "__match__":
            continue
        child["__fail__"] = trie
        queue.append(child)
    while queue:
        parent = queue.popleft()
        for key, child in parent.items():
            if key in ("__fail__", "__match__", "__depth__"):
                continue
            queue.append(child)
            fail = parent["__fail__"]
            while key not in fail and fail is not trie:
                fail = fail["__fail__"]
            child["__fail__"] = fail[key] if key in fail else trie
            if "__match__" not in child and "__match__" in child["__fail__"]:
                child["__match__"] = child["__fail__"]["__match__"]
    return trie


class StopSequences:
    """An immutable Aho-Corasick automaton over stop sequences.

    Any matched sequence signals stop. A :class:`StopSequences.Matcher` holds
    one stream's position in it.
    """

    class Matcher:
        """A position in a :class:`StopSequences` automaton."""

        def __init__(self, root):
            self._root = root
            self._node = root

        def advance(self, token: int) -> bool:
            """Consume one token. Returns whether a stop sequence completed."""
            node = self._node
            # Fail back until the token continues a match, or we hit the root.
            while token not in node and node is not self._root:
                node = node["__fail__"]
            if token in node:
                node = node[token]
            self._node = node
            return node.get("__match__") is not None

    def __init__(self, stop_sequences: Optional[Sequence[Sequence[int]]] = None):
        self._root = _build_trie(stop_sequences) if stop_sequences else {}

    def matcher(self) -> "StopSequences.Matcher":
        """A fresh matcher at the start of this automaton."""
        return self.Matcher(self._root)


TextState = Literal["normal", "reasoning", "tool", "stop", "header"]


def _check_state(state: str) -> None:
    if state not in get_args(TextState):
        raise ValueError(f"Unknown state {state!r}.")


class TextStateMachine:
    """Split streamed text into content, reasoning and tool calls.

    ``transitions`` maps a state to its ``(marker, next_state)`` pairs, where a
    ``next_state`` of ``None`` returns to the previous state. Markers match on
    text, so a marker split over tokens still matches.

    ``normal`` text is the content, ``reasoning`` text the reasoning and each
    visit to ``tool`` one tool call. ``stop`` ends the text: the reader is
    then ``stopped``. The text of ``header``, for the headers of a response
    format, is dropped. So are the newlines after a reasoning block or a tool
    call.

    Example:

        sm = TextStateMachine(
            {
                "normal": [("<think>", "reasoning"), ("<tool_call>", "tool")],
                "reasoning": [("</think>", "normal")],
                "tool": [("</tool_call>", "normal")],
            }
        )
        reader = sm.reader(state="normal")
        reader.feed("<think>Hmm.</think>Hi<tool_call>{}</tool_call>")
        # Delta(content="Hi", reasoning="Hmm.", tool_calls=("{}",))
    """

    @dataclass(frozen=True)
    class Delta:
        """New response text, as in a chat completion delta."""

        content: str = ""
        reasoning: str = ""
        tool_calls: tuple[str, ...] = ()

        def __add__(self, other: "TextStateMachine.Delta") -> "TextStateMachine.Delta":
            return TextStateMachine.Delta(
                content=self.content + other.content,
                reasoning=self.reasoning + other.reasoning,
                tool_calls=self.tool_calls + other.tool_calls,
            )

    class Reader:
        """One stream's position in a :class:`TextStateMachine`."""

        def __init__(self, machine: "TextStateMachine", *, state: TextState):
            _check_state(state)
            self._states = machine._states
            self._held = ""
            self._tool = ""
            self._previous = state
            self._after_block = False
            self._stop_word: str | None = None
            self._enter(state)

        @property
        def stopped(self) -> bool:
            return self._state == "stop"

        @property
        def stop_word(self) -> str | None:
            """The marker that moved the reader to ``stop``; None before."""
            return self._stop_word

        def _enter(self, state: TextState) -> None:
            self._state = state
            self._root, self._next = self._states.get(state, ({}, []))
            self._node = self._root

        def _add(
            self, delta: "TextStateMachine.Delta", text: str
        ) -> "TextStateMachine.Delta":
            if self._state == "normal":
                if self._after_block:
                    text = text.lstrip("\r\n")
                    if text:
                        self._after_block = False
                return delta + TextStateMachine.Delta(content=text)
            if self._state == "reasoning":
                return delta + TextStateMachine.Delta(reasoning=text)
            if self._state == "tool":
                self._tool += text
            # Text after a stop is dropped.
            return delta

        def _move(
            self, delta: "TextStateMachine.Delta", state: TextState | None
        ) -> "TextStateMachine.Delta":
            """``None`` is the previous state. Leaving ``tool`` closes the call."""
            if state is None:
                state = self._previous
            if state != self._state:
                if self._state == "tool":
                    delta = self._close_tool_call(delta)
                blocks = ("reasoning", "tool")
                self._after_block = state == "normal" and self._state in blocks
                self._previous = self._state
            self._enter(state)
            return delta

        def _close_tool_call(
            self, delta: "TextStateMachine.Delta"
        ) -> "TextStateMachine.Delta":
            tool_call = self._tool.strip()
            self._tool = ""
            if tool_call:
                delta += TextStateMachine.Delta(tool_calls=(tool_call,))
            return delta

        def feed(self, text: str) -> "TextStateMachine.Delta":
            """Read a chunk. Text that can still start a marker is held back."""
            delta = TextStateMachine.Delta()
            start = len(self._held)
            text = self._held + text
            begin = 0
            for i in range(start, len(text)):
                ch = text[i]
                node = self._node
                while ch not in node and node is not self._root:
                    node = node["__fail__"]
                self._node = node.get(ch, self._root)
                match = self._node.get("__match__")
                if match is not None:
                    before = text[begin : i + 1 - len(match[0])]
                    delta = self._add(delta, before)
                    delta = self._move(delta, self._next[match[1]])
                    if self.stopped:
                        self._stop_word = "".join(match[0])
                    begin = i + 1
            end = len(text) - self._node.get("__depth__", 0)
            delta = self._add(delta, text[begin:end])
            self._held = text[end:]
            return delta

        def finish(self, text: str = "") -> "TextStateMachine.Delta":
            """Read the last chunk, release the held text and close a tool call."""
            delta = self.feed(text)
            delta = self._add(delta, self._held)
            self._held = ""
            self._node = self._root
            return self._close_tool_call(delta)

    def __init__(
        self, transitions: dict[TextState, Sequence[tuple[str, TextState | None]]]
    ):
        # Per state: its marker trie and next states.
        self._states = {}
        for state, edges in transitions.items():
            _check_state(state)
            for _, next_state in edges:
                if next_state is not None:
                    _check_state(next_state)
            markers = [marker for marker, _ in edges]
            self._states[state] = (_build_trie(markers), [dst for _, dst in edges])

    def reader(self, *, state: TextState = "normal") -> "TextStateMachine.Reader":
        """A fresh reader that starts in ``state``."""
        return self.Reader(self, state=state)

    @classmethod
    def from_stop_words(cls, stop_words: Sequence[str]) -> "TextStateMachine":
        """A TextStateMachine whose stop words end the text."""
        return cls({"normal": [(w, "stop") for w in stop_words]})

    @classmethod
    def from_tokenizer(
        cls, tokenizer: TokenizerWrapper, *, tool_calls: bool = True
    ) -> "TextStateMachine":
        """A TextStateMachine with the markers of a tokenizer.

        With ``tool_calls=False``, ``tool_call_start`` does not start a tool
        call, but the transitions of a response format still can.
        """
        transitions = {}

        if tokenizer.has_thinking:
            transitions.setdefault("normal", []).append(
                (tokenizer.think_start, "reasoning")
            )
            transitions["reasoning"] = [(tokenizer.think_end, "normal")]

        if tokenizer.has_tool_calling:
            # A response format that goes to "tool" decides where calls start.
            targets = set()
            for edges in tokenizer.response_transitions.values():
                targets.update(dst for _, dst in edges)
            if tool_calls and "tool" not in targets:
                transitions.setdefault("normal", []).append(
                    (tokenizer.tool_call_start, "tool")
                )
            if tool_calls and tokenizer.has_thinking:
                transitions["reasoning"].append((tokenizer.tool_call_start, "tool"))
            # Back to the state the tool call started in.
            transitions["tool"] = (
                [(tokenizer.tool_call_end, None)] if tokenizer.tool_call_end else []
            )

        if tokenizer.structural_markers:
            for w in tokenizer.structural_markers:
                transitions.setdefault("normal", []).append((w, "normal"))

        for state, edges in tokenizer.response_transitions.items():
            transitions.setdefault(state, []).extend(edges)

        return cls(transitions)


class PromptProcessingBatch:
    """
    A batch processor for prompt tokens with support for incremental processing.

    This class handles batched prompt processing, managing KV caches and preparing
    tokens for generation. It supports extending, filtering, and splitting batches.
    """

    @dataclass
    class Response:
        uid: int
        progress: tuple
        end_of_segment: bool
        end_of_prompt: bool

    def __init__(
        self,
        model: nn.Module,
        uids: List[int],
        caches: List[List[Any]],
        tokens: Optional[List[List[int]]] = None,
        prefill_step_size: int = 2048,
        samplers: Optional[List[Sampler]] = None,
        fallback_sampler: Optional[Sampler] = None,
        logits_processors: Optional[List[List[LogitsProcessor]]] = None,
        stop_sequences: Optional[List[StopSequences]] = None,
        max_tokens: Optional[List[int]] = None,
        generation_batch=None,
    ):
        self.model = model
        self.uids = uids
        self.prompt_cache = _merge_caches(caches)
        self.tokens = tokens if tokens is not None else [[] for _ in uids]
        # The class that decodes after the prompt: the caller may hand in a
        # subclass (mlx-beam's speculative batch); VENDORED.md, generation batch.
        self.generation_batch = generation_batch or GenerationBatch

        self.prefill_step_size = prefill_step_size
        self.samplers = samplers if samplers is not None else []
        self.fallback_sampler = fallback_sampler or greedy_sampler
        self.logits_processors = (
            logits_processors if logits_processors is not None else []
        )
        self.stop_sequences = (
            stop_sequences
            if stop_sequences is not None
            else [StopSequences()] * len(uids)
        )
        self.max_tokens = (
            max_tokens
            if max_tokens is not None
            else [DEFAULT_MAX_TOKENS] * len(self.uids)
        )

    def __len__(self):
        return len(self.uids)

    def extract_cache(self, idx: int) -> List[Any]:
        return [c.extract(idx) for c in self.prompt_cache]

    def extend(self, batch):
        self.uids.extend(batch.uids)
        self.prompt_cache = _extend_cache(self.prompt_cache, batch.prompt_cache)
        self.tokens.extend(batch.tokens)
        self.samplers.extend(batch.samplers)
        self.logits_processors.extend(batch.logits_processors)
        self.max_tokens.extend(batch.max_tokens)
        self.stop_sequences.extend(batch.stop_sequences)

    def _copy(self):
        new_batch = self.__class__.__new__(self.__class__)
        new_batch.model = self.model
        new_batch.uids = list(self.uids)
        new_batch.prompt_cache = copy.deepcopy(self.prompt_cache)
        new_batch.tokens = list(self.tokens)
        new_batch.prefill_step_size = self.prefill_step_size
        new_batch.generation_batch = self.generation_batch
        new_batch.samplers = list(self.samplers)
        new_batch.fallback_sampler = self.fallback_sampler
        new_batch.logits_processors = list(self.logits_processors)
        new_batch.stop_sequences = list(self.stop_sequences)
        new_batch.max_tokens = list(self.max_tokens)
        return new_batch

    def split(self, indices: List[int]):
        indices = sorted(indices)
        indices_left = sorted(set(range(len(self.uids))) - set(indices))
        new_batch = self._copy()
        self.filter(indices_left)
        new_batch.filter(indices)

        return new_batch

    def filter(self, keep: List[int]):
        self.uids = [self.uids[idx] for idx in keep]
        if not keep:
            self.prompt_cache.clear()
        else:
            for c in self.prompt_cache:
                c.filter(keep)
        self.tokens = [self.tokens[idx] for idx in keep]
        self.samplers = [self.samplers[idx] for idx in keep]
        self.logits_processors = [self.logits_processors[idx] for idx in keep]
        self.max_tokens = [self.max_tokens[idx] for idx in keep]
        self.stop_sequences = [self.stop_sequences[idx] for idx in keep]

    def prompt(self, tokens: List[List[int]]):
        """
        Process prompt tokens through the model.

        Args:
            tokens: List of token sequences to process.
        """
        if len(self.uids) != len(tokens):
            raise ValueError("The batch length doesn't match the number of inputs")

        if not tokens:
            return

        # Add the tokens to the self.tokens so they represent the tokens
        # contained in the KV Cache.
        for sti, ti in zip(self.tokens, tokens):
            sti += ti

        # Calculate if we need to pad
        lengths = [len(p) for p in tokens]
        max_length = max(lengths)
        padding = [max_length - l for l in lengths]
        max_padding = max(padding)

        # Prepare the caches and inputs. Right pad if needed otherwise just
        # cast to array.
        if max_padding > 0:
            tokens = _right_pad_prompts(tokens, max_length=max_length)
            for c in self.prompt_cache:
                c.prepare(lengths=lengths, right_padding=padding)
        else:
            tokens = mx.array(tokens)

        # Actual prompt processing loop
        while tokens.shape[1] > 0:
            n_to_process = min(self.prefill_step_size, tokens.shape[1])
            self.model(tokens[:, :n_to_process], cache=self.prompt_cache)
            mx.eval([c.state for c in self.prompt_cache])
            mx.clear_cache()
            tokens = tokens[:, n_to_process:]

        # Finalize the cache if there was any padding
        if max_padding > 0:
            for c in self.prompt_cache:
                c.finalize()
            mx.eval([c.state for c in self.prompt_cache])
            mx.clear_cache()

    def quantize(self) -> bool:
        """A cache may change form between prefill and decoding (a prefill kept
        exact, quantized from here on); it says so with `quantized()`. Whether any
        did."""
        before = self.prompt_cache
        self.prompt_cache = [
            c.quantized() if hasattr(c, "quantized") else c for c in before
        ]
        return any(a is not b for a, b in zip(before, self.prompt_cache))

    def generate(self, tokens: List[List[int]]):
        """
        Transition from prompt processing to generation.

        Args:
            tokens: Final tokens for each sequence to start generation.

        Returns:
            A GenerationBatch ready for token generation.
        """
        if any(len(t) > 1 for t in tokens):
            self.prompt([t[:-1] for t in tokens])
        last_token = mx.array([t[-1] for t in tokens])

        self.quantize()

        generation = self.generation_batch(
            self.model,
            self.uids,
            last_token,
            self.prompt_cache,
            self.tokens,
            self.samplers,
            self.fallback_sampler,
            self.logits_processors,
            self.stop_sequences,
            self.max_tokens,
        )

        self.uids = []
        self.prompt_cache = []
        self.tokens = []
        self.samplers = []
        self.logits_processors = []
        self.max_tokens = []

        return generation

    @classmethod
    def empty(
        cls,
        model: nn.Module,
        fallback_sampler: Sampler,
        prefill_step_size: int = 2048,
        generation_batch=None,
    ):
        return cls(
            model=model,
            fallback_sampler=fallback_sampler,
            prefill_step_size=prefill_step_size,
            uids=[],
            caches=[],
            tokens=[],
            samplers=[],
            logits_processors=[],
            max_tokens=[],
            stop_sequences=[],
            generation_batch=generation_batch,
        )


# The buffers a decode step works with stay in the pool from step to step, 160 to
# 340 MiB a row for a 35B MoE and a 27B with draft heads. With no floor one row of
# the MoE wrote 88 tok/s instead of 103 with 1 GiB; with 1 GiB in all eight rows of
# the 27B wrote 238 instead of 267 (short context, 2026-12-24, M5 Ultra).
POOL_FLOOR_PER_ROW = 1 << 29
# The buffers a step works with that builds caches anew, in sizes of those
# caches: 4 with blocks of 5 tokens, 10 with 33. Twice as many keep a cycle of
# four rows as fast with blocks up to 9, and 5 ms faster with 17 or 33 (the caches
# of a 12B alone, 2026-12-24, M5 Ultra); they take 18 GiB instead of 10.
REBUILD_BUFFERS = 6


# A layer that is padded, joined and, where a row left, cut takes up to so many times
# its joined size at once, and one that is only cut and trimmed up to 1.7 times
# (2026-12-24, computed on the CPU).
LAYER_TAKES, CUT_TAKES = 3, 2
# All layers in one go take up to so many times their size, and no more than so many
# of the largest: the first are done before the last are sent off. At most 1.6 times and
# 19.2 layers, with 8 to 48 layers of 0.5 to 850 MiB (2027-01-01, M5 Ultra).
LAYERS_TAKE, MOST_AT_ONCE = 2, 24
# The same for layers that are unpacked in a step: 5.2 to 7.7 of the ten of Qwen4 35B,
# with two to four rows of 3,000 to 24,000 tokens (2027-01-02, M5 Ultra).
MOST_UNPACKED = 8
# The room in new buffers for the next call where not even a narrow one fits now: the
# valve lets through 64 tokens at the least once there is room (placeholder).
SHORT_CALL = 64
# Why a prefill call reads no more, where the valve cut it.
NO_ROOM = "memory has no room for more"


def _takes_in_one_go(sizes):
    """What the copies of layers of `sizes` bytes take at the most, all in one go."""
    return min(LAYERS_TAKE * sum(sizes), MOST_AT_ONCE * max(sizes, default=0))


def _cache_arrays(caches) -> List[mx.array]:
    # Every instance attribute, read as storage (the state property slices
    # the KV arrays and would copy them); a field this walk does not know
    # about is exactly the one that would be left to chain.
    out = []
    for c in caches:
        for leaf in getattr(c, "caches", None) or (c,):
            if leaf is None:
                continue
            for v in vars(leaf).values():
                if v is None or isinstance(v, (int, float, str, bool)):
                    continue
                for _, a in tree_flatten(v):
                    if isinstance(a, mx.array):
                        out.append(a)
    return out


class GenerationBatch:
    """
    A batched token generator that manages multiple sequences in parallel.

    This class handles the generation phase after prompt processing, managing
    KV caches, sampling, and stop sequence detection for multiple sequences.
    """

    @dataclass
    class Response:
        uid: int
        token: int
        logprobs: mx.array
        finish_reason: Optional[str]
        prompt_cache: Optional[List[Any]]
        all_tokens: Optional[List[int]]

    # Told after a step is sent off, for a model that gets rows from disk while
    # the step runs (VENDORED.md, late rows).
    late_rows = None

    def __init__(
        self,
        model: nn.Module,
        uids: List[int],
        inputs: mx.array,
        prompt_cache: List[Any],
        tokens: List[List[int]],
        samplers: Optional[List[Sampler]],
        fallback_sampler: Sampler,
        logits_processors: Optional[List[List[LogitsProcessor]]],
        stop_sequences: List[StopSequences],
        max_tokens: List[int],
    ):
        self.model = model
        self.uids = uids
        self.prompt_cache = prompt_cache
        self.tokens = tokens

        self.samplers = samplers
        self.fallback_sampler = fallback_sampler
        self.logits_processors = logits_processors
        self.stop_sequences = stop_sequences
        self.max_tokens = max_tokens

        if self.samplers and len(self.samplers) != len(self.uids):
            raise ValueError("Insufficient number of samplers provided")
        if self.logits_processors and len(self.logits_processors) != len(self.uids):
            raise ValueError("Insufficient number of logits_processors provided")

        self._current_tokens = None
        self._current_logprobs = []
        self._next_tokens = inputs
        self._next_logprobs = []
        self._token_context = [TokenBuffer(t) for t in tokens]
        self._num_tokens = [0] * len(self.uids)
        self._matchers = [ss.matcher() for ss in stop_sequences]

        if self.uids:
            self._step()

    def __len__(self):
        return len(self.uids)

    def extend(self, batch):
        """Extend this batch with another generation batch."""
        self.uids.extend(batch.uids)
        self.prompt_cache = _extend_cache(self.prompt_cache, batch.prompt_cache)
        self.tokens.extend(batch.tokens)
        self.samplers.extend(batch.samplers)
        self.logits_processors.extend(batch.logits_processors)
        self.max_tokens.extend(batch.max_tokens)
        self.stop_sequences.extend(batch.stop_sequences)
        if self._current_tokens is None:
            self._current_tokens = batch._current_tokens
            self._current_logprobs = batch._current_logprobs
        elif batch._current_tokens is not None:
            self._current_tokens = mx.concatenate(
                [self._current_tokens, batch._current_tokens]
            )
            self._current_logprobs.extend(batch._current_logprobs)
        if self._next_tokens is None:
            self._next_tokens = batch._next_tokens
            self._next_logprobs = batch._next_logprobs
        elif batch._next_tokens is not None:
            self._next_tokens = mx.concatenate([self._next_tokens, batch._next_tokens])
            self._next_logprobs.extend(batch._next_logprobs)
        self._token_context.extend(batch._token_context)
        self._num_tokens.extend(batch._num_tokens)
        self._matchers.extend(batch._matchers)

    def _step(self) -> Tuple[List[int], List[mx.array]]:
        """
        Perform a single generation step.

        Returns:
            Tuple of token list and logprobs list.
        """
        self._current_tokens = self._next_tokens
        self._current_logprobs = self._next_logprobs
        inputs = self._current_tokens

        # Forward pass
        logits = self.model(inputs[:, None], cache=self.prompt_cache)
        logits = logits[:, -1, :]

        # Logits processors
        token_context = []
        if any(self.logits_processors):
            processed_logits = []
            for e in range(len(self.uids)):
                sample_logits = logits[e : e + 1]
                # Only sequences with processors need a context.
                processors = self.logits_processors[e] or ()
                if processors:
                    context = self._token_context[e].update_and_fetch(inputs[e : e + 1])
                    token_context.append(context)
                    for processor in processors:
                        sample_logits = processor(context, sample_logits)
                processed_logits.append(sample_logits)
            logits = mx.concatenate(processed_logits, axis=0)

        # Normalize the logits
        logprobs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)

        # One batched call when the batch shares a sampler.
        samplers = [
            self.fallback_sampler if s is None else s
            for s in (self.samplers or [None] * len(self.uids))
        ]
        if not samplers or all(s is samplers[0] for s in samplers):
            sampled = (samplers[0] if samplers else self.fallback_sampler)(logprobs)
        else:
            sampled = mx.concatenate(
                [s(logprobs[e : e + 1]) for e, s in enumerate(samplers)], axis=0
            )

        # Assign the next step to member variables and start computing it
        # asynchronously, the state of the cache with it: a lazy per-step
        # assignment keeps one Metal buffer per chaining layer per token alive
        # (mlx-lm#1332, #1845; VENDORED.md, cache eval).
        self._next_tokens = sampled
        self._next_logprobs = list(logprobs)
        mx.async_eval(
            self._next_tokens,
            self._next_logprobs,
            token_context,
            _cache_arrays(self.prompt_cache),
        )
        if self.late_rows is not None:
            self.late_rows.fed()

        # Eval the current tokens and current logprobs. After that also add
        # them to self.tokens so that it always represents the tokens contained
        # in the KV Cache.
        mx.eval(inputs, self._current_logprobs)
        inputs = inputs.tolist()
        for sti, ti in zip(self.tokens, inputs):
            sti.append(ti)
        return inputs, self._current_logprobs

    def extract_cache(self, idx: int) -> List[Any]:
        return [c.extract(idx) for c in self.prompt_cache]

    def filter(self, keep: List[int]):
        """Filter the batch to keep only the specified indices."""
        self.uids = [self.uids[idx] for idx in keep]
        if not keep:
            self.prompt_cache.clear()
        else:
            for c in self.prompt_cache:
                c.filter(keep)
        self.tokens = [self.tokens[idx] for idx in keep]
        self.samplers = [self.samplers[idx] for idx in keep]
        self.logits_processors = [self.logits_processors[idx] for idx in keep]
        self.max_tokens = [self.max_tokens[idx] for idx in keep]
        self.stop_sequences = [self.stop_sequences[idx] for idx in keep]

        self._next_tokens = self._next_tokens[keep] if keep else None
        self._next_logprobs = [self._next_logprobs[idx] for idx in keep]
        if not keep:
            # An empty batch keeps nothing of the step before: extend()
            # would otherwise concatenate onto the stale current tokens of
            # every batch that was emptied (verify cycles, which take the
            # next tokens, never replace them) and hold their arrays alive.
            self._current_tokens = None
            self._current_logprobs = []
        self._token_context = [self._token_context[idx] for idx in keep]
        self._num_tokens = [self._num_tokens[idx] for idx in keep]
        self._matchers = [self._matchers[idx] for idx in keep]

    def rebuilt_bytes(self) -> int:
        """The size of the caches that every step builds anew."""
        return 0

    def window_bytes(self) -> int:
        """The size of the sliding windows, which a step with drafts builds anew."""
        windows = [c for c in self.prompt_cache if isinstance(c, BatchRotatingKVCache)]
        return sum(c.nbytes for c in windows)

    def unpacked_bytes(self, width: int, picks: int) -> int:
        """What a step of `width` tokens a row unpacks of the quantized caches beside an
        indexer: of each layer all of it, for one row no more than the `picks` tokens that
        each of its own reads."""

        def unpacked(c):
            length = c.keys[0].shape[2]
            read = length if len(self.uids) > 1 else min(length, width * picks)
            codes = (c.keys[0].nbytes + c.values[0].nbytes) * read // length
            return codes * 8 // c.bits * c.keys[1].dtype.size

        lists = [c.caches for c in self.prompt_cache if isinstance(c, CacheList)]
        parts = [c for c in itertools.chain(*lists) if hasattr(c, "bits")]
        layers = [unpacked(c) for c in parts if c.keys is not None]
        if not picks or not layers:
            return 0
        return min(LAYERS_TAKE * sum(layers), MOST_UNPACKED * max(layers))

    # Whether the next step writes one token a row, also where it could draft.
    is_plain = False
    # The most tokens a step writes into the caches of a row, and how many steps
    # drafted.
    widest_step = 1
    cycles = 0

    def paused(self, is_idle: bool = True):
        """Other work came after the last step. `is_idle`: it waited for what
        the step sent off, and sent nothing off itself."""

    def next(self) -> List[Response]:
        """
        Generate the next batch of tokens.

        Returns:
            List of Response objects for each sequence in the batch.
        """
        if not self.uids:
            return []

        tokens, logprobs = self._step()

        keep = []
        responses = []
        for i in range(len(self.uids)):
            finish_reason = None

            self._num_tokens[i] += 1
            if self._num_tokens[i] >= self.max_tokens[i]:
                finish_reason = "length"

            if self._matchers[i].advance(tokens[i]):
                finish_reason = "stop"

            if finish_reason is not None:
                responses.append(
                    self.Response(
                        uid=self.uids[i],
                        token=tokens[i],
                        logprobs=logprobs[i],
                        finish_reason=finish_reason,
                        prompt_cache=self.extract_cache(i),
                        all_tokens=self.tokens[i],
                    )
                )
            else:
                keep.append(i)
                responses.append(
                    self.Response(
                        uid=self.uids[i],
                        token=tokens[i],
                        logprobs=logprobs[i],
                        finish_reason=None,
                        prompt_cache=None,
                        all_tokens=None,
                    )
                )

        if len(keep) < len(self.uids):
            self.filter(keep)

        return responses

    @classmethod
    def empty(
        cls,
        model: nn.Module,
        fallback_sampler: Sampler,
    ):
        return cls(
            model=model,
            fallback_sampler=fallback_sampler,
            uids=[],
            inputs=mx.array([], dtype=mx.uint32),
            prompt_cache=[],
            tokens=[],
            samplers=[],
            logits_processors=[],
            max_tokens=[],
            stop_sequences=[],
        )


@dataclass
class BlockStall:
    """A round in which the one row left in the prompt batch found no
    room: at an image block, or alone on the valve while rows wait for
    their blocks (VENDORED.md, parking)."""

    uid: int
    # Tokens the call must hold whole for the row: to the block's end, or
    # the width it asked for when it stands at no block.
    need: int
    # The row heads the queue of waiting rows: it stays in the prompt batch
    # until it fits or another row passes it; any other row joins the queue.
    front: bool
    # The round counts towards refusing the row: it heads the queue and no
    # query of the valve saw room for anybody this round. The valve answers
    # the queries and the round's width from one reading of memory
    # (`PrefillValve.round`), so a row a query saw room for runs instead of
    # stalling, uncounted, round after round.
    counts: bool
    # The row's block is what found no room; else (no block, or a block that
    # fits while the row's call does not) the refusal names the valve.
    at_block: bool = True


@dataclass
class PromptStart:
    """What a prompt that waited without a cache goes on from (VENDORED.md, late
    start)."""

    # What is left to read.
    segments: List[List[int]]
    cache: List[Any]
    # The tokens the cache holds.
    tokens: List[int]
    # Called once the prompt comes in; False: it cannot, and goes.
    begin: Callable[[], bool]


def _last_token_alone(segments):
    """The segments that have tokens, the last token in one of its own."""
    segments = [segment for segment in segments if segment]
    if segments and len(segments[-1]) != 1:
        segments[-1:] = [segments[-1][:-1], segments[-1][-1:]]
    return segments


class BatchGenerator:
    """
    A batch generator implements continuous batching.

    This class provides automatic management of prompt processing and generation
    batches, handling the transition between the two.

    It also allows for segmented prompt processing which guarantees that the
    generator will stop at these boundaries when processing an input.
    """

    def __init__(
        self,
        model: nn.Module,
        *,
        max_tokens: int = 128,
        stop_tokens: Optional[Sequence[Sequence[int]]] = None,
        sampler: Optional[Sampler] = None,
        logits_processors: Optional[List[LogitsProcessor]] = None,
        completion_batch_size: int = 32,
        prefill_batch_size: int = 8,
        prefill_step_size: int = 2048,
        prefill_slice: int = 512,
        decode_share: float = 0.5,
        decode_config: Optional[Callable[[int], dict]] = None,
        max_kv_size: Optional[int] = None,
        stream=None,
        generation_batch=None,
        on_step=None,
        prompt_batch=None,
        prefill_valve=None,
        prefill_scope=None,
        start_of=None,
        prefill_pace=None,
        decode_gate=None,
    ):
        self.model = model
        self.max_tokens = max_tokens
        # Called with each decode step's responses before the next step
        # runs: the caller's per-token bookkeeping (a reasoning budget that
        # arms a forced close) must see a token before the step after it,
        # not when this call returns after several (VENDORED.md, scheduler).
        self.on_step = on_step
        # Asked before every prefill call for the width it may have (None:
        # not this round), told the width before and afterwards; VENDORED.md,
        # prefill valve.
        self.prefill_valve = prefill_valve
        # Gives a context that holds while a prefill call runs, for its tokens and
        # those that follow; VENDORED.md, prefill scope.
        self.prefill_scope = prefill_scope
        # Asked with its uid for the PromptStart of a prompt inserted with an
        # empty cache list, each time it could come in: one that waits holds no
        # cache. None: the prompt goes (VENDORED.md, late start).
        self.start_of = start_of
        # Asked before every decode step whether it has room, and told when it
        # begins and ends; VENDORED.md, decode gate.
        self.decode_gate = decode_gate
        # For the gate alone: what the cache of a row takes in its first call, and how
        # many tokens of a quantized one a token reads at the most.
        self.row_bytes = self.picks = 0
        # The gate held the last round back: the caller makes room.
        self.decode_held = False
        # Prompts that are read had no room among the rows that decode in the last
        # round: they wait as they are, and nobody else comes in.
        self.join_held = False
        self._gated_rows = []
        self.sampler = sampler or greedy_sampler
        self.logits_processors = logits_processors or []
        self.uid_count = 0
        self.prefill_step_size = prefill_step_size
        self.generation_batch = generation_batch or GenerationBatch
        # The class that prefills: the caller may hand in a subclass (mlx-beam's
        # priming batch feeds the draft head along); VENDORED.md, generation batch.
        self.prompt_batch = prompt_batch or PromptProcessingBatch
        # A model call cannot be interrupted, so its width is the wait a
        # newcomer sees. 512 ran at 125 tok/s against 114 for 2048 on a
        # 27B GDN hybrid (2026-09-13, M4 Pro 64 GB); VENDORED.md, scheduler.
        self.prefill_slice = max(1, prefill_slice)
        # Asked for the width instead, and told how long each call took. The slice
        # then only says which rows went short; VENDORED.md, prefill pace.
        self.prefill_pace = prefill_pace
        # Decode wall time granted per prefill wall time while both share
        # the worker; 0 = one decode step per prefill step, as upstream.
        self.decode_share = max(0.0, decode_share)
        # MLX configuration that holds while a decode step runs, and only
        # there, by the bytes of the batch's caches; VENDORED.md, decode config.
        self.decode_config = decode_config
        self.prefill_batch_size = prefill_batch_size
        self.completion_batch_size = completion_batch_size
        self.max_kv_size = max_kv_size

        self._stream = stream or generation_stream

        self._default_stop_sequences = StopSequences(
            stop_tokens if stop_tokens else None,
        )
        self._uid_count = 0
        self._prompt_batch = self.prompt_batch.empty(
            self.model,
            self.sampler,
            prefill_step_size=prefill_step_size,
            generation_batch=self.generation_batch,
        )
        self._generation_batch = self.generation_batch.empty(self.model, self.sampler)
        self._unprocessed_sequences = deque()
        self._currently_processing = []
        self._prefill_turn = False
        self._last_prefill_s = 0.0
        # Prefill calls in a row that left rows short (VENDORED.md,
        # scheduler (4)); at two, one call admits nobody. The streak is
        # about the rows of its first call and ends with them.
        self._starved = 0
        self._starved_rows = set()
        # The layers of the prompt batch whose rows are not in buffers of the
        # batch alone yet, each with the bytes its copy takes, and the rows that
        # came in last.
        self._apart = []
        self._newcomers = set()
        # No prompt comes in while those that are here are read: one of them had
        # to go for want of room (set by the caller).
        self.is_closed = False
        # The last prefill call for /health: tokens of each row, rows, and what kept it
        # from reading more.
        self.last_prefill = None
        # No prompt comes in at all, for as long as the caller says so, but those at
        # the head of the queue that are `returning`.
        self.holds_prompts = False
        self.returning = set()
        # The guarded calls that ran, for /health.
        self.starved_calls = 0
        # Rounds the prefill valve held back for memory.
        self.stalled_calls = 0
        # Stalled rounds in a row; a prefill call that ran resets it. The
        # caller reads it to relieve a stall that would never end by itself.
        self.stall_streak = 0
        # Until then rows decode without a round between their steps
        # (`hold_prefill`). 0 once a prefill call ran or a row left.
        self._held_until = 0.0
        # Rows whose image block does not fit beside the others wait here,
        # a queue in arrival order, with their _currently_processing
        # entries beside them (VENDORED.md, parking). A batch each: in one
        # buffer every row would take what the longest takes.
        self._parked = []
        self._parked_processing = []
        # Last round's block stall, or None; every round that reaches the
        # width decision sets it anew. Nobody is admitted while it stands.
        self.block_stall = None
        # Rounds a row alone at an image block found no room, and rows
        # parked; for /health.
        self.block_stalls = 0
        self.parked_rows = 0

        self._counters = BatchCounters()

        self._old_wired_limit = maybe_set_recommended_wired_limit()

    @property
    def stream(self):
        return self._stream

    def close(self):
        # None as well where the constructor raised before it wired anything.
        if getattr(self, "_old_wired_limit", None) is not None:
            mx.synchronize(self._stream)
            mx.set_wired_limit(self._old_wired_limit)
            self._old_wired_limit = None

    def __del__(self):
        self.close()

    @contextlib.contextmanager
    def stats(self):
        """The work this generator does while the block runs.

        Readings are taken on entry and exit and subtracted, so nested windows
        each report their own interval.
        """
        stats = BatchStats()
        start = BatchCountersSnapshot(**asdict(self._counters))
        try:
            yield stats
        finally:
            end = BatchCountersSnapshot(**asdict(self._counters))
            stats += BatchCountersSnapshot.between(start, end)

    def insert(
        self,
        prompts: List[List[int]],
        max_tokens: Optional[List[int]] = None,
        caches: Optional[List[List[Any]]] = None,
        all_tokens: Optional[List[List[int]]] = None,
        samplers: Optional[List[Sampler]] = None,
        logits_processors: Optional[List[List[LogitsProcessor]]] = None,
        stop_sequences: Optional[List[StopSequences]] = None,
    ):
        return self.insert_segments(
            [[p] for p in prompts],
            max_tokens,
            caches,
            all_tokens,
            samplers,
            logits_processors,
            stop_sequences,
        )

    def insert_segments(
        self,
        segments: List[List[List[int]]],
        max_tokens: Optional[List[int]] = None,
        caches: Optional[List[List[Any]]] = None,
        all_tokens: Optional[List[List[int]]] = None,
        samplers: Optional[List[Sampler]] = None,
        logits_processors: Optional[List[List[LogitsProcessor]]] = None,
        stop_sequences: Optional[List[StopSequences]] = None,
    ):
        num_segments = len(segments)

        max_tokens = max_tokens or [self.max_tokens] * num_segments
        all_tokens = all_tokens or [[] for _ in segments]
        samplers = _normalize_samplers(samplers, n=num_segments, fallback=self.sampler)
        logits_processors = _normalize_logits_processors(
            logits_processors or [self.logits_processors] * num_segments,
            n=num_segments,
        )
        stop_sequences = stop_sequences or (
            [self._default_stop_sequences] * num_segments
        )

        caches = caches or [None] * num_segments

        # Validate before touching any state: ``zip`` pairs up to the shortest.
        opts = {
            "max_tokens": max_tokens,
            "caches": caches,
            "all_tokens": all_tokens,
            "samplers": samplers,
            "logits_processors": logits_processors,
            "stop_sequences": stop_sequences,
        }
        for k, v in opts.items():
            if len(v) != num_segments:
                raise ValueError(
                    f"Option {k} must have one entry per segment: expected "
                    f"{num_segments}, got {len(v)}."
                )

        uids = list(range(self._uid_count, self._uid_count + num_segments))
        pending = []
        for uid, seq, m, c, at, s, lp, sm in zip(
            uids,
            segments,
            max_tokens,
            caches,
            all_tokens,
            samplers,
            logits_processors,
            stop_sequences,
        ):
            seq = _last_token_alone(seq)
            if not seq:
                raise ValueError(f"Sequence {uid} has an empty prompt.")
            if m <= 0:
                raise ValueError(f"Sequence {uid}'s max_tokens must be > 0.")
            if c is None:
                c = make_prompt_cache(self.model, self.max_kv_size)
            pending.append((uid, seq, m, c, at, s, lp, sm))

        self._unprocessed_sequences.extend(pending)
        self._uid_count += num_segments

        return uids

    def _find_uids(self, uids):
        uids = set(uids)
        results = {}
        for i, uid_i in enumerate(self._generation_batch.uids):
            if uid_i in uids:
                results[uid_i] = (2, i)
        for i, uid_i in enumerate(self._prompt_batch.uids):
            if uid_i in uids:
                results[uid_i] = (1, i)
        for i, seq in enumerate(self._unprocessed_sequences):
            if seq[0] in uids:
                results[seq[0]] = (0, i)
        for i, batch in enumerate(self._parked):
            if batch.uids[0] in uids:
                results[batch.uids[0]] = (3, i)
        return results

    def extract_cache(self, uids):
        results = {}
        for uid, (stage, idx) in self._find_uids(uids).items():
            if stage == 0:
                results[uid] = self._unprocessed_sequences[idx][3:5]
            elif stage == 1:
                results[uid] = (
                    self._prompt_batch.extract_cache(idx),
                    self._prompt_batch.tokens[idx],
                )
            elif stage == 3:
                results[uid] = (
                    self._parked[idx].extract_cache(0),
                    self._parked[idx].tokens[0],
                )
            else:
                results[uid] = (
                    self._generation_batch.extract_cache(idx),
                    self._generation_batch.tokens[idx],
                )
        return results

    def remove(self, uids, return_prompt_caches=False):
        caches = {}
        if return_prompt_caches:
            # While the caches of rows that came in wait for their copy, to give one
            # of the batch back would make it.
            kept = self._prompt_batch.uids if self.rows_waiting else ()
            caches = self.extract_cache([uid for uid in uids if uid not in kept])

        found = self._find_uids(uids)
        keep = (
            set(range(len(self._unprocessed_sequences))),
            set(range(len(self._prompt_batch))),
            set(range(len(self._generation_batch))),
            set(range(len(self._parked))),
        )
        for stage, idx in found.values():
            keep[stage].remove(idx)

        if len(keep[0]) < len(self._unprocessed_sequences):
            self._unprocessed_sequences = deque(
                x for i, x in enumerate(self._unprocessed_sequences) if i in keep[0]
            )
        if len(keep[1]) < len(self._prompt_batch):
            self._prompt_batch.filter(sorted(keep[1]))
            self._currently_processing = [
                x for i, x in enumerate(self._currently_processing) if i in keep[1]
            ]
        if len(keep[2]) < len(self._generation_batch):
            self._generation_batch.filter(sorted(keep[2]))
        if len(keep[3]) < len(self._parked):
            self._parked = [x for i, x in enumerate(self._parked) if i in keep[3]]
            self._parked_processing = [
                x for i, x in enumerate(self._parked_processing) if i in keep[3]
            ]
        prefilled = [uid for uid, (stage, _) in found.items() if stage in (1, 3)]
        if prefilled:
            self.join_held = False
            self._part([caches[uid][0] for uid in prefilled if uid in caches])
        decoded = [uid for uid, (stage, _) in found.items() if stage == 2]
        if decoded:
            self.settle([caches[uid][0] for uid in decoded if uid in caches])
        if self.block_stall is not None and self.block_stall.uid in set(uids):
            # The stall row is gone; a stall that no longer stands would
            # hold the admission for ever.
            self.block_stall = None
        self._held_until = 0.0

        return caches

    @property
    def prompt_cache_nbytes(self):
        total = sum(c.nbytes for p in self._unprocessed_sequences for c in p[3])
        total += sum(c.nbytes for c in self._prompt_batch.prompt_cache)
        total += sum(c.nbytes for c in self._generation_batch.prompt_cache)
        total += sum(c.nbytes for batch in self._parked for c in batch.prompt_cache)
        return total

    def _make_batch(self, n: int):
        uids = []
        caches = []
        tokens = []
        samplers = []
        logits_processors = []
        max_tokens = []
        stop_sequences = []
        for _ in range(n):
            sequence = self._unprocessed_sequences.popleft()
            uids.append(sequence[0])
            caches.append(sequence[3])
            tokens.append(sequence[4])
            samplers.append(sequence[5])
            logits_processors.append(sequence[6])
            max_tokens.append(sequence[2])
            stop_sequences.append(sequence[7])
            self._currently_processing.append(
                [sequence[1], 0, sum(len(s) for s in sequence[1])]
            )

        return self.prompt_batch(
            model=self.model,
            uids=uids,
            caches=caches,
            tokens=tokens,
            prefill_step_size=self.prefill_step_size,
            samplers=samplers,
            fallback_sampler=self.sampler,
            logits_processors=logits_processors,
            stop_sequences=stop_sequences,
            max_tokens=max_tokens,
            generation_batch=self.generation_batch,
        )

    def _trim_pool(self):
        """Give the buffer pool of MLX back once it holds more than the KV
        cache of the batch, old copies of that cache, beside the buffers the
        steps work with (VENDORED.md, buffer pool)."""
        pool, batch = mx.get_cache_memory(), self._generation_batch
        if pool <= POOL_FLOOR_PER_ROW * max(len(batch), 2):
            return
        size = sum(a.nbytes for a in _cache_arrays(batch.prompt_cache))
        if pool > size + REBUILD_BUFFERS * batch.rebuilt_bytes():
            mx.clear_cache()

    def _decode_step(self):
        batch = self._generation_batch
        if self.decode_config is None:
            return batch.next()
        size = sum(c.nbytes for c in batch.prompt_cache)
        with mx.config.scoped_update(**self.decode_config(size)):
            return batch.next()

    def _gated_step(self):
        """A decode step, or None where the gate finds no room for it."""
        gate, batch = self.decode_gate, self._generation_batch
        if gate is None:
            return self._decode_step()
        rows, cycles = len(batch), batch.cycles
        grows = _growth(batch.prompt_cache, rows, has_windows=True)
        rebuilt = batch.window_bytes()
        # Without room for drafts it does without them, before anybody gives way.
        for width in (1,) if gate.is_last else dict.fromkeys((batch.widest_step, 1)):
            batch.is_plain = width == 1
            drafts = width > 1
            gate.unpacks = drafts and batch.unpacked_bytes(width, self.picks)
            if gate.opens(grows(rows * width), rows, drafts, rebuilt):
                break
        else:
            self.decode_held = True
            return None
        # Rows that came to others or left them are copied in the next step, and in the
        # one in which a row ends beside others its cache is cut out.
        before, self._gated_rows = self._gated_rows, [*batch.uids]
        is_price = before == batch.uids or set(before).isdisjoint(batch.uids)
        gate.begin_step()
        step = self._decode_step()
        is_price = is_price and batch.uids in (self._gated_rows, [])
        gate.end_step(is_price, batch.cycles > cycles)
        return step

    def beside(self, come, rows, tokens=1, gone=0):
        """What `rows` rows with the caches `come` take more among those that decode,
        each with room for `tokens` more: all lie in one buffer a layer then, each as
        long as the longest. `gone` bytes go while that is copied, a layer at a time.
        Shapes only, nothing is computed."""
        batch = self._generation_batch
        rows += len(batch)
        together = _extend_cache(copy.deepcopy(batch.prompt_cache), come)
        sizes = [c.nbytes for c in together]
        more = sum(sizes) - sum(c.nbytes for c in batch.prompt_cache) - gone
        grows = _growth(together, rows, has_windows=True)(rows * tokens)
        return max(more, 0) + LAYER_TAKES * max(sizes, default=0) + grows

    def _may_decode(self, rows):
        """Whether the prompts `rows`, which are read, have room among the rows that
        decode, also for the step that writes their first token."""
        if self.decode_gate is None:
            return True
        here = copy.deepcopy(self._prompt_batch.prompt_cache)
        for cache in here:
            cache.filter(rows)
        come = [c.quantized() if hasattr(c, "quantized") else c for c in here]
        gone = sum(c.nbytes for c in here)
        return self.decode_gate.joins(self.beside(come, len(rows), gone=gone), len(rows))

    def _next(self):
        generation_responses = []
        prompt_responses = []
        self.decode_held = False
        last_prefill_s = self._last_prefill_s
        sharing = bool(self._currently_processing or self._unprocessed_sequences)

        # Generate tokens first. While a prefill shares the worker, decode
        # for a share of that prefill's wall time and hand the tokens back
        # at once; the prefill call follows in the next _next, the two
        # alternate (VENDORED.md, scheduler).
        if len(self._generation_batch) > 0 and not self._prefill_turn:
            budget = self.decode_share * last_prefill_s
            tic = time.perf_counter()
            while True:
                step = self._gated_step()
                if step is None:
                    break
                if self.on_step is not None and step:
                    self.on_step(step)
                generation_responses += step
                self._counters.generation_tokens += len(step)
                self._counters.generation_steps += 1
                self._trim_pool()
                is_one_done = any(r.finish_reason is not None for r in step)
                if is_one_done:
                    self._held_until = 0.0
                if (
                    len(self._generation_batch) == 0
                    or time.perf_counter() - tic >= budget
                    # A finished row's cache is a lazy slice of the batch
                    # buffers until the caller evaluates it; stepping on
                    # would copy the whole batch KV every step meanwhile.
                    or is_one_done
                ):
                    break
            self._counters.decode_time += time.perf_counter() - tic
            if self.decode_held:
                # Nobody is read either: that would take what is short here.
                self._last_prefill_s = 0.0
                return prompt_responses, generation_responses
            if sharing and generation_responses:
                # A full batch takes no prompt in: the turn would come to nothing.
                # A held one is judged when the step began: two steps at the least
                # follow each other, or the regulator would never get a price.
                self._prefill_turn = (
                    len(self._generation_batch) < self.completion_batch_size
                    and tic >= self._held_until
                )
                return prompt_responses, generation_responses
        self._prefill_turn = False

        # Exit early because we already have our hands full with decoding
        if len(self._generation_batch) >= self.completion_batch_size:
            self._last_prefill_s = 0.0
            return prompt_responses, generation_responses

        here = set(self._prompt_batch.uids)
        here.update(batch.uids[0] for batch in self._parked)
        if self._starved_rows.isdisjoint(here):
            # The rows the streak was about are gone, finished or cancelled.
            self._starved = 0

        # Check if we have sequences and add them to the prompt batch
        n = min(
            self.prefill_batch_size - len(self._prompt_batch),
            # A prompt goes in only with a row to decode in (VENDORED.md,
            # row limit).
            self.completion_batch_size
            - len(self._generation_batch)
            - len(self._prompt_batch),
            len(self._unprocessed_sequences),
        )
        guarded = n > 0 and self._starved >= 2 and bool(self._currently_processing)
        if guarded:
            # Starvation guard: the rows already here get this call alone.
            n = 0
        if n > 0 and (self._parked or self.block_stall is not None):
            # Rows wait for an image block to fit: a newcomer would push
            # them behind itself again, for as long as newcomers arrive.
            n = 0
        if self._held_until and self._currently_processing:
            # The rows here had no room for their call or for the copy of their
            # caches. Nobody can join them before they had it, and a look at who waits
            # takes time.
            n = 0
        waiting = len(self._currently_processing)
        self.is_closed = self.is_closed and (waiting > 0 or bool(self._parked))
        if self.is_closed or self.holds_prompts or self.join_held:
            first = itertools.takewhile(
                lambda seq: seq[0] in self.returning, self._unprocessed_sequences
            )
            n = min(n, sum(1 for _ in first))
        if not self._put_together():
            return self._stalled(prompt_responses, generation_responses)
        n = self._come_in(n)
        if n > 0:
            here = len(self._prompt_batch)
            self._prompt_batch.extend(self._make_batch(n))
            _, width = self._next_call()
            for layer in self._prompt_batch.prompt_cache:
                _own_buffers(layer, width or SHORT_CALL)
            if not self._apart:
                self._newcomers = set()
            self._newcomers.update(self._prompt_batch.uids[here:])
            self._apart = self._not_copied()
            if not self._put_together():
                return self._stalled(prompt_responses, generation_responses)

        # Split the prompt sequences to the ones moving to generation and the rest
        keep = []
        split = []
        for i, seq in enumerate(self._currently_processing):
            if _is_read(seq[0]):
                split.append(i)
            else:
                keep.append(i)

        was_held = self.join_held
        self.join_held = bool(split) and not self._may_decode(split)
        if self.join_held:
            if not self._generation_batch.uids:
                # No answer ends whose memory they could get.
                return self._stalled(prompt_responses, generation_responses)
            self._generation_batch.paused(is_idle=False)
            self._last_prefill_s = 0.0
            return prompt_responses, generation_responses
        if was_held:
            self.stall_streak = 0

        # Actually split off part of the prompt batch and start generation
        if split:
            last_inputs = [self._currently_processing[i][0][0] for i in split]
            progress = [(self._currently_processing[i][2],) * 2 for i in split]
            self._currently_processing = [self._currently_processing[i] for i in keep]
            moved = self._prompt_batch.split(split)
            is_copied = self._is_tight(self._prompt_batch.prompt_cache, moved.prompt_cache)
            if is_copied:
                self._part([moved.prompt_cache])
                if moved.quantize():
                    self._copy_layers(moved.prompt_cache, (), lambda c: c.nbytes)
            gen_batch = moved.generate(last_inputs)
            for i, p in enumerate(progress):
                prompt_responses.append(
                    PromptProcessingBatch.Response(
                        gen_batch.uids[i],
                        p,
                        True,
                        True,
                    )
                )
            self._generation_batch.extend(gen_batch)
            if self.decode_gate is not None:
                gen_batch.prompt_cache = []  # else the buffers of before stay
                self.settle()
            self._generation_batch.paused(is_idle=False)
            if not self._apart:
                self._newcomers = set()
            if not is_copied:
                self._apart = self._not_copied()
            if self._currently_processing or self._parked:
                # Hand the finished prompt over now; its first token comes
                # at the top of the next call, not behind another prefill
                # step of the others or of a row brought back from waiting.
                if 0 < waiting <= split[0]:
                    # Only newcomers ready on arrival went over, and the rows
                    # that were here got no call: that counts for the guard.
                    self._went_short(self._prompt_batch.uids[:waiting])
                return prompt_responses, generation_responses

        # From the queries that bring a waiting row back to the round's
        # width, the valve decides against one reading of memory
        # (VENDORED.md, parking).
        valve = self.prefill_valve
        with contextlib.nullcontext() if valve is None else valve.round():
            return self._prefill_round(prompt_responses, generation_responses, guarded)

    def _prefill_round(self, prompt_responses, generation_responses, guarded=False):
        # Rows waiting for their image block to fit come back once nothing
        # else prefills: the prompt batch is empty, or holds only the row
        # the last round's block stall left there (VENDORED.md, parking).
        lot_was_empty = not self._parked
        head, by_query = False, False
        stall = self.block_stall
        if not lot_was_empty and (
            not self._currently_processing
            or (stall is not None and self._prompt_batch.uids == [stall.uid])
        ):
            head, by_query = self._unpark()

        if not self._currently_processing:
            self._last_prefill_s = 0.0
            return prompt_responses, generation_responses

        # One model call, as wide as the shortest current segment: nobody is
        # padded, and the width is capped by the step and the slice.
        remaining = [len(seq[0][0]) for seq in self._currently_processing]
        rows = len(remaining)
        context = max(map(len, self._prompt_batch.tokens))
        caches = self._prompt_batch.prompt_cache
        widest = self._widest_call(rows, context, caches, guarded)
        width = min(min(remaining), widest)
        widths = getattr(self._prompt_batch, "block_widths", None)
        # Whether a block stall is on is decided by every round that gets
        # here; a stall row heads the queue of waiting rows when the lot was
        # empty before this round or it was brought back as the head.
        self.block_stall = None
        limit = reason = self._width_reason
        front = lot_was_empty or head
        if self.prefill_valve is not None:
            # A call that stops at a block anyway is not one the valve cuts.
            asked = width if widths is None else widths(width)[0]
            allowed = self.prefill_valve.width(asked * rows)
            if allowed is None:
                # Not even the narrowest call fits under the memory ceiling
                # now: nobody is prefilled this round, decoding goes on.
                if rows == 1 and widths is not None:
                    # A row alone at an image block, or alone while others
                    # wait, stalls as a block stall: an admission next round
                    # would park it behind the newcomers.
                    _, _, needs = widths(width)
                    uid = self._prompt_batch.uids[0]
                    if uid in needs or not lot_was_empty:
                        # A block the valve has room for is not what stalled:
                        # then it was the row's call, and the refusal says so.
                        at_block = uid in needs and not self._room_for(needs[uid])
                        self._block_stall(
                            uid, needs.get(uid, width), front, by_query, at_block
                        )
                return self._stalled(prompt_responses, generation_responses)
            if allowed < asked * rows:
                width, reason = max(1, allowed // rows), NO_ROOM
                if not self.prefill_valve.samples:
                    # It is too high; the first call that is measured corrects it.
                    reason += ", by the guess of the warm-up"
        full = min(widest, self.prefill_slice)
        if max(remaining) >= full and width < full // 4:
            uids = self._prompt_batch.uids
            self._went_short(u for u, r in zip(uids, remaining) if r >= full)
        else:
            self._starved = 0
        if widths is not None:
            # An image block is never cut (VENDORED.md, block width): the call
            # stops at the next block's start, or grows to the blocks' end
            # when the valve has room for that; else the rows that need the
            # growth wait, and the rest run at the cut width.
            cut, grown, needs = widths(width)
            width = cut
            if grown > cut and not self._room_for(grown, rows):
                uids = self._prompt_batch.uids
                forcing = [i for i, uid in enumerate(uids) if needs.get(uid, 0) > cut]
                if len(forcing) < rows:
                    self._park(forcing)
                else:
                    # Everybody forces: the first that fits alone runs alone.
                    stay = next(
                        (i for i in forcing if self._fits_by_itself(i, needs[uids[i]])),
                        None,
                    )
                    fits = stay is not None
                    stay = 0 if stay is None else stay
                    uid, need = uids[stay], needs[uids[stay]]
                    self._park([i for i in forcing if i != stay])
                    if not fits:
                        self._block_stall(uid, need, front, by_query)
                        return self._stalled(prompt_responses, generation_responses)
                    width = need
            elif grown > cut:
                width = grown

        # The padded width is what the call costs.
        tokens = width * len(self._currently_processing)
        if self.prefill_valve is not None:
            # Rows that wait at an image block are not in the call.
            context = max(map(len, self._prompt_batch.tokens))
            rows = len(self._currently_processing)
            self._tell_valve(rows, context, self._prompt_batch.prompt_cache)
            if self.decode_gate is not None and not self.prefill_valve.has_way(tokens):
                return self._stalled(prompt_responses, generation_responses)

        prompts = []
        for i, seq in enumerate(self._currently_processing):
            response = PromptProcessingBatch.Response(
                self._prompt_batch.uids[i], 0, False, False
            )
            segments = seq[0]
            prompts.append(segments[0][:width])
            segments[0] = segments[0][width:]
            if len(segments[0]) == 0:
                segments.pop(0)
                response.end_of_segment = True
            # By the row's own tokens: a row padded for a call over another
            # row's block has not reached the call's width.
            seq[1] += len(prompts[-1])
            response.progress = (seq[1], seq[2])
            prompt_responses.append(response)

        if width > widest:
            reason = "an image block is read whole"
        elif width < widest and reason == limit:
            reason = "the prompt has no more up to its next boundary"
        self.last_prefill = {"tokens": width, "rows": len(prompts), "reason": reason}
        if self.prefill_valve is not None:
            self.prefill_valve.begin(tokens)

        # Process the prompts
        self._counters.prompt_tokens += sum(len(p) for p in prompts)
        tic = time.perf_counter()
        # Rows are read ahead for a call as wide, under a limit no wider than had room.
        with self._scope_of(prompts, widest if self.decode_gate is None else width):
            self._prompt_batch.prompt(prompts)
            _keep_windows(self._prompt_batch.prompt_cache)
        self._generation_batch.paused()
        toc = time.perf_counter()
        self._counters.prompt_time += toc - tic
        self._last_prefill_s = toc - tic
        self.stall_streak = 0
        self._held_until = 0.0
        if guarded:
            # Counted when the guarded call ran, for /health.
            self.starved_calls += 1
        if self.prefill_valve is not None and not self._apart:
            # What a copy takes says nothing about a token.
            self.prefill_valve.observe(tokens)
        if self.prefill_pace is not None and not self._apart:
            context = max(map(len, self._prompt_batch.tokens))
            self.prefill_pace.observe(tokens, context, toc - tic)
        self._apart = []

        return prompt_responses, generation_responses

    def _scope_of(self, prompts, widest):
        """The context for a call that reads `prompts`: per row the tokens before
        them, they, and `widest` of those that follow, for the next call. The last
        token, a segment of its own, is read by a decode step."""
        if self.prefill_scope is None:
            return contextlib.nullcontext()
        left = [
            list(itertools.islice(itertools.chain(*seq[0][:-1]), widest))
            for seq in self._currently_processing
        ]
        return self.prefill_scope(list(zip(self._prompt_batch.tokens, prompts, left)))

    def _went_short(self, uids):
        """Counts a call in which the rows `uids` went short; a streak is
        about the rows of its first call."""
        if not self._starved:
            self._starved_rows = set(uids)
        self._starved += 1

    def _stalled(self, prompt_responses, generation_responses):
        self._generation_batch.paused(is_idle=False)
        self.stalled_calls += 1
        self.stall_streak += 1
        self._last_prefill_s = 0.0
        return prompt_responses, generation_responses

    @property
    def is_prefill_held(self):
        return bool(self._held_until) and bool(self._currently_processing)

    def hold_prefill(self, seconds):
        """The round stalled: rows that decode go on for `seconds` before the next
        one asks for room, or until a row leaves, whose memory may be that room."""
        self._held_until = time.perf_counter() + seconds

    def _block_stall(self, uid, need, front, by_query, at_block=True):
        self.block_stall = BlockStall(uid, need, front, front and not by_query, at_block)
        if at_block:
            self.block_stalls += 1

    def _widest_call(self, rows, context, caches, is_beside=False):
        """The widest a call over `rows` rows may be that writes into `caches`, the
        longest behind `context` tokens. `is_beside`: somebody waits for its end, though
        nobody decodes."""
        self._tell_valve(rows, context, caches)
        width, self._width_reason = self.prefill_slice, "--prefill-slice is the limit"
        if self.prefill_pace is not None:
            # Prompts that wait do not count: all that can come in are in before a
            # call, and the others only wait longer when the calls read slower.
            is_alone = not (is_beside or len(self._generation_batch))
            width = self.prefill_pace.width(rows, context, is_alone)
            self._width_reason = self.prefill_pace.reason
        if self.prefill_step_size < width:
            width = self.prefill_step_size
            self._width_reason = "--prefill-step-size is the limit"
        return width

    def _tell_valve(self, rows, context, caches):
        """What the next question to the valve is about, for a call can take more the
        longer the cache is: `rows` rows, the longest with `context` tokens, and the
        buffers they have."""
        if self.prefill_valve is not None:
            self.prefill_valve.context = context * rows
            self.prefill_valve.batch_rows = rows
            self.prefill_valve.grows = _growth(caches, rows)
            if self.row_bytes and not any(c.nbytes for c in caches) and caches:
                # Rows that begin: their caches are made in the call.
                self.prefill_valve.grows = lambda tokens: self.row_bytes * rows

    @property
    def rows_waiting(self):
        """The rows that came in and whose caches are not copied yet, in their
        order. Until then all rows hold the buffers of all, also of one that left."""
        came_in = self._newcomers if self._apart else ()
        return [uid for uid in self._prompt_batch.uids if uid in came_in]

    def _not_copied(self):
        """The layers of the prompt batch and their bytes. That is what a copy takes
        also when a row leaves before it: the buffers of all are computed first."""
        return [(c, c.nbytes) for c in self._prompt_batch.prompt_cache if c.nbytes]

    def _next_call(self, coming=(), caches=()):
        """The next call, with the prompts `coming` of the queue in: the rows that read,
        and the widest it may be. That is the shortest segment, whole image blocks, and
        no more than the valve lets through, 0 where that is nothing. A row whose last
        token is left decodes that, and counts for no call. The valve knows then which
        call it is asked about. `caches`: what the call writes into as it is; those that
        are made anew for it have room."""
        rows = [seq[0] for seq in self._currently_processing]
        rows = [*zip(rows, self._prompt_batch.tokens)]
        rows += [(seq[1], seq[4]) for seq in coming]
        reads = [
            (len(segments[0]), len(tokens))
            for segments, tokens in rows
            if not _is_read(segments)
        ]
        n, context = len(reads), max((tokens for _, tokens in reads), default=0)
        widest = self._widest_call(max(n, 1), context, caches, n < len(rows))
        if not n:
            return 0, 1
        widest = min(widest, *(left for left, _ in reads))
        if self.prefill_valve is not None:
            allowed = self.prefill_valve.peek(widest * n)
            if allowed is None:
                return n, 0
            widest = min(widest, max(1, allowed // n))
        widths = getattr(self._prompt_batch, "block_widths", None)
        if widths is not None:
            blocks = [(seq[0], len(seq[4])) for seq in coming]
            widest = max(widest, widths(widest, blocks)[1])
        return n, widest

    def _come_in(self, n):
        """How many of the next `n` prompts come in. Those without a cache get one
        for the question whether there is room, and give it back when they have to
        wait on. All stay in the queue, and count as waiting, until that is settled."""
        waiting, coming = self._unprocessed_sequences, []
        asked = list(itertools.islice(waiting, max(n, 0)))
        for seq in asked:
            if seq[3]:
                coming.append((seq, seq, lambda: True))
            elif (start := self.start_of(seq[0])) is not None:
                rest = _last_token_alone(start.segments)
                ready = (seq[0], rest, seq[2], start.cache, start.tokens, *seq[5:])
                coming.append((seq, ready, start.begin))
        n = self._room_to_join([ready for _, ready, _ in coming])
        come = [ready for _, ready, begin in coming[:n] if begin()]
        back = [seq for seq, _, _ in coming[n:]]
        behind = itertools.islice(waiting, len(asked), None)
        self._unprocessed_sequences = deque([*come, *back, *behind])
        return len(come)

    def note_row(self):
        """After the first call of a prompt that is alone, for the gate: what its cache
        takes, and what it takes more for so many tokens that its buffers grow."""
        caches = self._prompt_batch.prompt_cache
        self.row_bytes = sum(c.nbytes for c in caches)
        self.picks = max(getattr(m, "unpacks", 0) for m in self.model.modules())
        return self.row_bytes, _growth(caches, 1, True)(BatchKVCache.step)

    def _room_to_join(self, coming):
        """How many of the prompts `coming` may come in: all rows then lie in one
        buffer a layer, each as long as the longest. The others wait, and the
        rows here go on. A prompt with nobody before it comes in, so that room
        is made for it or it is refused."""
        n = len(coming)
        if self.prefill_valve is None:
            return n
        here = self._prompt_batch.prompt_cache
        old, layer = sum(c.nbytes for c in here), max((c.nbytes for c in here), default=0)
        rows = len(self._prompt_batch)
        with self.prefill_valve.round():
            while n > (0 if rows else 1):
                # The batch as it would be: its shapes, nothing is computed.
                come = _merge_caches([seq[3] for seq in coming[:n]])
                reads, width = self._next_call(coming[:n])
                together = _extend_cache(copy.deepcopy(here), come)
                for cache in together:
                    _own_buffers(cache, width or SHORT_CALL)
                size = sum(c.nbytes for c in together)
                if rows and self.decode_gate is not None:
                    layer = LAYER_TAKES * max((c.nbytes for c in together), default=0)
                # A row that begins has no cache yet.
                begins = sum(not seq[4] for seq in coming[:n])
                beside = max(size - old, begins * self.row_bytes, 0) + layer
                if width and self.prefill_valve.peek(reads * width, beside) is not None:
                    break
                n -= 1
        return n

    def _put_together(self):
        """The rows that are here go into one buffer a layer. The next call copies
        them on its way where all have room beside it. Else they are copied now,
        as many layers at a time as have room: their old buffers go before the
        next are copied, unless the prompt cache or a row that waits holds those
        of a row that came in. False: not one layer has room now. Rows that only
        parted take no more than before, and one layer goes at any rate."""
        valve = self.prefill_valve
        if valve is None or not self._apart:
            return True
        reads, width = self._next_call(caches=self._prompt_batch.prompt_cache)
        call = valve.takes(reads * width)
        # A hard limit counts also what lies there only while they are copied.
        is_hard = self.decode_gate is not None
        one = LAYER_TAKES if is_hard else 1
        sizes = [size for _, size in self._apart]
        copies = [_takes_in_one_go(sizes)] if is_hard else sizes
        # Where no call fits, none takes the copy along.
        if width and valve.make_room([*copies, call]) > len(copies):
            return True
        with valve.round():
            while self._apart:
                n = valve.make_room([one * size for _, size in self._apart])
                n = n or int(not self.rows_waiting)
                if not n:
                    return False
                mx.eval(_cache_arrays(c for c, _ in self._apart[:n]))
                mx.synchronize()  # the old buffers go when the GPU is done
                del self._apart[:n]
        return True

    def _part(self, left=()):
        """Rows parted, `left` are the caches of those that left: each gets
        buffers of its own now, for until then every one holds the buffers of
        all. As many layers at a time as have room, one at the least, since
        together they take no more than before."""
        stay, together = self._prompt_batch.prompt_cache, {}
        waited = {id(c): size for c, size in self._apart}
        if self.rows_waiting:
            # Beside a row that came in they wait for room (`_put_together`), also
            # the layers that were copied and are cut now.
            self._apart = [(c, waited.get(id(c), n)) for c, n in self._not_copied()]
            stay = []
        else:
            together = {c: LAYER_TAKES * size for c, size in waited.items()}
            self._apart = []
        cut = 1 if self.decode_gate is None else CUT_TAKES
        self._copy_layers(stay, left, lambda c: together.get(id(c), cut * c.nbytes))

    def settle(self, left=()):
        """Rows came into the decode batch or left it, `left` are the caches of
        those that left. The next step and whoever keeps `left` copy them, all
        layers beside the buffers of before; where the decode gate leaves no room
        for that, some layers at a time now."""
        stay = self._generation_batch.prompt_cache
        if self._is_tight(stay, *left):
            one = CUT_TAKES if left else LAYER_TAKES
            self._copy_layers(stay, left, lambda c: one * c.nbytes)

    def _is_tight(self, *copies):
        """Whether the decode gate leaves no room to copy all layers of the caches in
        `copies` at once, beside what there is."""
        if self.decode_gate is None or self.prefill_valve is None:
            return False
        sizes = [c.nbytes for caches in copies for c in caches]
        return self.prefill_valve.make_room([_takes_in_one_go(sizes)]) == 0

    def _copy_layers(self, stay, left, takes):
        """The rows of `stay` and of each of `left` in buffers of their own;
        `takes(cache)`: the bytes that lie there while a layer is copied."""
        layers = [
            [c for c in layer if c is not None]
            for layer in itertools.zip_longest(stay, *left)
        ]
        valve = self.prefill_valve
        with contextlib.nullcontext() if valve is None else valve.round():
            while layers:
                n = len(layers)
                if valve is not None:
                    sizes = [sum(map(takes, layer)) for layer in layers]
                    n = valve.make_room(sizes)
                arrays = _cache_arrays(itertools.chain(*layers[: n or 1]))
                parts, is_forced = [arrays], not n and self.decode_gate is not None
                if is_forced:
                    if valve.relieve():
                        continue
                    # One goes at any rate, buffer by buffer: each leaves before the
                    # next, and one is less than what stays free under the limit.
                    parts = [[a] for a in arrays]
                with mx.stream(self._stream):
                    for together in parts:
                        if is_forced:
                            self.decode_gate.make_way(together[0].nbytes)
                        mx.eval(together)
                        mx.synchronize()
                del layers[: n or 1]

    def _room_for(self, width, rows=1):
        """Whether the valve would let a call of `width` through whole; asked
        without counting, for a call that may not be made. Of several rows some
        can wait instead, one alone cannot."""
        if self.prefill_valve is None:
            return True
        if rows == 1:
            return self.prefill_valve.fits(width)
        allowed = self.prefill_valve.peek(width * rows)
        return allowed is not None and allowed >= width * rows

    def _fits_by_itself(self, i, need):
        """Whether row `i` of the prompt batch could run its image block of `need`
        tokens alone: by its own tokens and buffers, as they are once the others wait.
        Nothing is computed for that."""
        alone = self._prompt_batch._copy()
        alone.filter([i])
        self._tell_valve(1, len(alone.tokens[0]), alone.prompt_cache)
        return self._room_for(need)

    def _fits_alone(self, batch, seq):
        """Whether the row of `batch` (its _currently_processing entry
        `seq`) could run alone now, asked as the round would ask: the
        valve's width for the row's own call, and room for its block whole
        when it stands at one."""
        widest = self._widest_call(1, len(batch.tokens[0]), batch.prompt_cache)
        width = min(len(seq[0][0]), widest)
        asked, _, needs = batch.block_widths(width)
        if self.prefill_valve is not None and self.prefill_valve.peek(asked) is None:
            return False
        need = needs.get(batch.uids[0])
        return need is None or self._room_for(need)

    def _park(self, indices):
        """Rows leave the prompt batch for the lot, in batch order, behind
        the rows waiting there (VENDORED.md, parking)."""
        if not indices:
            return
        moved = []
        for i in sorted(indices):
            moved.append(self._prompt_batch._copy())
            moved[-1].filter([i])
            self._parked_processing.append(self._currently_processing[i])
        stay = [i for i in range(len(self._prompt_batch)) if i not in indices]
        self._prompt_batch.filter(stay)
        self._currently_processing = [self._currently_processing[i] for i in stay]
        self._parked += moved
        self.parked_rows += len(moved)
        self._part([batch.prompt_cache for batch in moved])

    def _take(self, idx):
        """Row `idx` of the lot joins the prompt batch, which is empty: its caches
        are its own already."""
        self._prompt_batch.extend(self._parked.pop(idx))
        self._currently_processing.append(self._parked_processing.pop(idx))

    def _unpark(self):
        """Bring a waiting row back (VENDORED.md, parking): the queue's head
        when it fits alone, else the first row behind it that does, else
        the head. Returns (head, by_query): whether the row now in the
        prompt batch heads the queue, and whether a query of the valve put
        it there."""
        if self._currently_processing and not self.block_stall.front:
            self._park([0])
        head = bool(self._currently_processing)
        if head and self._fits_alone(
            self._prompt_batch, self._currently_processing[0]
        ):
            return True, True
        for j in range(len(self._parked)):
            if not self._fits_alone(self._parked[j], self._parked_processing[j]):
                continue
            if head:
                # The head yields for this round and keeps its place: it
                # parks in front of the lot.
                lot, procs = self._parked, self._parked_processing
                self._parked, self._parked_processing = [], []
                self._park([0])
                self._parked += lot
                self._parked_processing += procs
                j += 1
            self._take(j)
            return j == 0, True
        if not head:
            self._take(0)
        return True, False

    def next(self):
        """
        Get the next batch of responses.

        Returns:
            Tuple of prompt processing responses and generation responses.
        """
        with mx.stream(self._stream):
            return self._next()

    def next_generated(self):
        """
        Return only generated tokens ignoring batch generation responses.

        Returns:
            List of GenerationBatch.Response objects
        """
        with mx.stream(self._stream):
            while True:
                prompt_responses, generation_responses = self._next()
                if not generation_responses and prompt_responses:
                    continue
                return generation_responses


@dataclass
class BatchResponse:
    """
    A data object to hold a batch generation response.

    Args:
        texts: (List[str]): The generated text for each prompt.
        stats (BatchStats): Statistics about the generation.
        caches: Optional prompt caches for each sequence.
        token_ids (Optional[List[List[int]]]): The generated token IDs for each
            prompt. Only present when ``return_token_ids=True``.
        logprobs (Optional[List[List[float]]]): The per-token log-probabilities
            of the sampled tokens for each prompt. Only present when
            ``return_logprobs=True``.
    """

    texts: List[str]
    stats: BatchStats
    caches: Optional[List[List[Any]]]
    token_ids: Optional[List[List[int]]] = None
    logprobs: Optional[List[List[float]]] = None


def batch_generate(
    model,
    tokenizer,
    prompts: List[List[int]],
    prompt_caches: Optional[List[List[Any]]] = None,
    max_tokens: Union[int, List[int]] = 128,
    verbose: bool = False,
    return_prompt_caches: bool = False,
    return_token_ids: bool = False,
    return_logprobs: bool = False,
    **kwargs,
) -> BatchResponse:
    """
    Generate responses for the given batch of prompts.

    Args:
       model (nn.Module): The language model.
       tokenizer (PreTrainedTokenizer): The tokenizer.
       prompts (List[List[int]]): The input prompts.
       prompt_caches (List[List[Any]], optional): Pre-computed prompt-caches
          for each input prompt. Note, unlike ``generate_step``, the caches
          won't be updated in-place.
       verbose (bool): If ``True``, print tokens and timing information.
          Default: ``False``.
       max_tokens (Union[int, List[int]): Maximum number of output tokens. This
          can be per prompt if a list is provided.
       return_prompt_caches (bool): Return the prompt caches in the batch
          responses. Default: ``False``.
       return_token_ids (bool): Return the generated token IDs in the batch
          responses. Default: ``False``.
       return_logprobs (bool): Return the per-token log-probability of the
          sampled token for each generated token. Useful for reinforcement
          learning (e.g. RLOO, PPO) where behavior log-probabilities are needed
          for importance weighting. Default: ``False``.
       kwargs: The remaining options get passed to :obj:`BatchGenerator`.
          See :obj:`BatchGenerator` for more details.
    """

    gen = BatchGenerator(
        model,
        stop_tokens=[[t] for t in tokenizer.eos_token_ids],
        **kwargs,
    )
    num_samples = len(prompts)
    fin = 0
    if verbose:
        print(f"[batch_generate] Finished processing 0/{num_samples} ...", end="\r")

    if isinstance(max_tokens, int):
        max_tokens = [max_tokens] * len(prompts)

    uids = gen.insert(prompts, max_tokens, caches=prompt_caches)
    results = {uid: [] for uid in uids}
    logprob_results = {uid: [] for uid in uids} if return_logprobs else None
    prompt_caches = {}
    with gen.stats() as stats:
        while responses := gen.next_generated():
            for r in responses:
                if r.finish_reason is not None:
                    if return_prompt_caches:
                        prompt_caches[r.uid] = r.prompt_cache
                    if verbose:
                        fin += 1
                        print(
                            f"[batch_generate] Finished processing {fin}/{num_samples} ...",
                            end="\r",
                        )
                if r.finish_reason != "stop":
                    results[r.uid].append(r.token)
                    if return_logprobs:
                        logprob_results[r.uid].append(r.logprobs[r.token].item())
    gen.close()
    if verbose:
        print(f"[batch_generate] Finished processing {fin}/{num_samples}")

    # Return results in correct order
    texts = [tokenizer.decode(results[uid]) for uid in uids]
    caches = [prompt_caches[uid] for uid in uids] if return_prompt_caches else None
    token_ids = [results[uid] for uid in uids] if return_token_ids else None
    logprobs = [logprob_results[uid] for uid in uids] if return_logprobs else None
    if verbose:
        print(
            f"[batch_generate] Prompt: {stats.prompt_tokens} tokens, {stats.prompt_tps:.3f} tokens-per-sec"
        )
        print(
            f"[batch_generate] Generation: {stats.generation_tokens} tokens, "
            f"{stats.generation_tps:.3f} tokens-per-sec"
        )
        print(f"[batch_generate] Peak memory: {stats.peak_memory:.3f} GB")
    return BatchResponse(texts, stats, caches, token_ids, logprobs)


def main():
    parser = setup_arg_parser()
    args = parser.parse_args()

    if args.seed is not None:
        mx.random.seed(args.seed)

    # Load the prompt cache and metadata if a cache file is provided
    using_cache = args.prompt_cache_file is not None
    if using_cache:
        prompt_cache, metadata = load_prompt_cache(
            args.prompt_cache_file,
            return_metadata=True,
        )
        if isinstance(prompt_cache[0], QuantizedKVCache):
            if args.kv_bits is not None and args.kv_bits != prompt_cache[0].bits:
                raise ValueError(
                    "--kv-bits does not match the kv cache loaded from --prompt-cache-file."
                )
            if args.kv_group_size != prompt_cache[0].group_size:
                raise ValueError(
                    "--kv-group-size does not match the kv cache loaded from --prompt-cache-file."
                )

    # Building tokenizer_config
    tokenizer_config = (
        {} if not using_cache else json.loads(metadata["tokenizer_config"])
    )
    tokenizer_config["trust_remote_code"] = args.trust_remote_code

    model_path = args.model
    if using_cache:
        if model_path is None:
            model_path = metadata["model"]
        elif model_path != metadata["model"]:
            raise ValueError(
                f"Providing a different model ({model_path}) than that "
                f"used to create the prompt cache ({metadata['model']}) "
                "is an error."
            )
    model_path = model_path or DEFAULT_MODEL

    model, tokenizer, config = load(
        model_path,
        adapter_path=args.adapter_path,
        tokenizer_config=tokenizer_config,
        model_config={"quantize_activations": args.quantize_activations},
        return_config=True,
        trust_remote_code=args.trust_remote_code,
    )
    for eos_token in args.extra_eos_token:
        tokenizer.add_eos_token(eos_token)

    template_kwargs = {}
    if args.chat_template_config is not None:
        template_kwargs = json.loads(args.chat_template_config)

    prompt = args.prompt.replace("\\n", "\n").replace("\\t", "\t")
    prompt = sys.stdin.read() if prompt == "-" else prompt
    use_chat_template = not args.ignore_chat_template and tokenizer.has_chat_template
    if use_chat_template:
        if args.system_prompt is not None:
            messages = [{"role": "system", "content": args.system_prompt}]
        else:
            messages = []
        messages.append({"role": "user", "content": prompt})

        has_prefill = args.prefill_response is not None
        if has_prefill:
            messages.append({"role": "assistant", "content": args.prefill_response})
        prompt = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            continue_final_message=has_prefill,
            add_generation_prompt=not has_prefill,
            **template_kwargs,
        )

        # Treat the prompt as a suffix assuming that the prefix is in the
        # stored kv cache.
        if using_cache:
            messages[-1]["content"] = "<query>"
            test_prompt = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                continue_final_message=has_prefill,
                add_generation_prompt=not has_prefill,
            )
            prompt = prompt[test_prompt.index("<query>") :]

    if args.image:
        processor = load_processor(config)
        if processor is None:
            raise ValueError(f"The model {model_path} does not take images.")
        from PIL import Image

        images = [np.asarray(Image.open(f).convert("RGB")) for f in args.image]
        prompt, media_inputs = processor(prompt, images=images)
    else:
        media_inputs = {}
    prompt = tokenizer.encode(prompt, add_special_tokens=not use_chat_template)

    if media_inputs:
        input_embeddings = model.embed_inputs(mx.array(prompt), **media_inputs)
        # The prefill runs on another stream: compute the media rows first.
        mx.eval(input_embeddings)
    else:
        input_embeddings = None

    if args.draft_model is not None:
        draft_model, draft_tokenizer = load(args.draft_model)
        if draft_tokenizer.vocab_size != tokenizer.vocab_size:
            raise ValueError("Draft model tokenizer does not match model tokenizer.")
    else:
        draft_model = None
    sampler = make_sampler(
        args.temp,
        args.top_p,
        args.min_p,
        args.min_tokens_to_keep,
        top_k=args.top_k,
        xtc_probability=args.xtc_probability,
        xtc_threshold=args.xtc_threshold,
        xtc_special_tokens=tokenizer.encode("\n") + list(tokenizer.eos_token_ids),
    )
    response = generate(
        model,
        tokenizer,
        prompt,
        max_tokens=args.max_tokens,
        verbose=args.verbose,
        sampler=sampler,
        max_kv_size=args.max_kv_size,
        prefill_step_size=args.prefill_step_size,
        prompt_cache=prompt_cache if using_cache else None,
        kv_bits=args.kv_bits,
        kv_group_size=args.kv_group_size,
        quantized_kv_start=args.quantized_kv_start,
        draft_model=draft_model,
        num_draft_tokens=args.num_draft_tokens,
        input_embeddings=input_embeddings,
    )
    if not args.verbose:
        print(response)


if __name__ == "__main__":
    print(
        "Calling `python -m mlx_lm.generate...` directly is deprecated."
        " Use `mlx_lm.generate...` or `python -m mlx_lm generate ...` instead."
    )
    main()

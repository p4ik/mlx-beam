"""Proposers: what drafts the tokens a speculative cycle verifies.

A proposer is asked for up to `depth` draft tokens after the token the target
just sampled, given the hidden state that produced it; after the verify it is
told which drafts held, so a proposer with its own history (the MTP head's KV
cache) stays in step with the target. The target's own logits decide every
committed token, the proposer only saves forward passes: for a greedy row it
drafts its argmax, for a sampled row it draws through the row's `choose`,
the same filtered Gumbel-max under the same position key the verify uses -
the draft then agrees with the target exactly when both argmaxes agree. A
proposer without a head (`lookup.LookupProposer`) proposes copies from the
row's own context instead.
"""

from __future__ import annotations

import functools
import inspect
import logging
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol

import mlx.core as mx
import mlx.nn as nn

from mlx_beam._vendor.mlx_lm.layers.attention import create_attention_mask
from mlx_beam._vendor.mlx_lm.layers.rope import (
    Llama3RoPE,
    ProportionalRoPE,
    SuScaledRoPE,
    YarnRoPE,
)
from mlx_beam._vendor.mlx_lm.models.cache import CacheList, KVCache
from mlx_beam.engine.layout import text_model
from mlx_beam.package import (
    file_inside,
    part,
    read_manifest,
    read_object,
    verify_part_file,
)

logger = logging.getLogger("beam.proposer")


class Proposer(Protocol):
    kind: str
    depth: int

    def propose(
        self,
        uid: int,
        hidden: mx.array,
        token: mx.array,
        choose: Callable[[mx.array, int], mx.array] | None = None,
        depth: int | None = None,
    ) -> mx.array:
        """Up to `depth` draft ids (lazy, shape (n,); None: the proposer's
        own depth) following `token` (shape (1,)), given the target's hidden
        state at that position ((1, 1, H)). `choose(logits, i)` turns the
        (1, V) logits of draft i into its token ((1,)); None means argmax.
        A proposer with `free_depth` true (a lookup, a chain that holds one;
        the chain's head drafts as asked) drafts up to its own `depth`
        whatever `depth` it is asked, 0 included; the cycle verifies a longer
        draft as far as the row's processors hold still and, under an exact
        mode, as wide as `max_width`. One without it is asked for the cap at
        most, and of a longer draft only the `depth` it was asked for runs.
        The cycle tells a proposer that has `cut(uid, n)` the n that run. The
        proposer is set before the engine starts. An empty array means:
        nothing to draft, decode this step
        plainly - and the pair (hidden, token) was not consumed: the cycle
        delivers it through `follow`."""

    def commit(self, uid: int, hidden: mx.array, tokens: list[int]) -> None:
        """The verify's outcome: `tokens` are the drafts that held (in order),
        `hidden` ((1, m, H)) the target's hidden state at each of them."""

    def follow(self, uid: int, hidden: mx.array | None, token: mx.array) -> None:
        """The row moved one token without this proposer: `token` ((1,))
        follows the position whose hidden state is `hidden` ((1, 1, H)) -
        the pair a `propose` at that position would have carried. `hidden`
        None names the last primed position, whose pair the prefill left
        open (the prompt's last token, fed by the first decode step)."""

    def begin(
        self,
        uid: int,
        prompt_len: int,
        snapshot: list | None,
        tokens: list[int] | None = None,
        covered: int | None = None,
    ) -> None:
        """A row starts: its prompt length (for a proposer that bounds its
        history), the history to resume from, if the prefix store had one
        at the position the prefill starts, the request's prompt tokens,
        the covered prefix included, and `covered`, that position (None:
        not known); a proposer that keeps no context ignores them, one
        written without an argument is called without it (`begin_takes`).
        A proposer with `sit_out(uid)` hears after `begin` of a row that
        never drafts. An answer that paused begins again with the length of its
        prompt and covers more."""

    def prime(self, uid: int, hidden: mx.array, tokens: list[int], start: int) -> None:
        """A prefill chunk: `hidden` ((1, L, H)) the target's hidden state at
        prompt positions `start` .. `start + L - 1`, `tokens` the L tokens at
        those positions - the pair of position t is (hidden[t], tokens[t+1]),
        the last one waits for the token that follows the chunk."""

    def snapshot(self, uid: int) -> list | None:
        """The row's history as arrays and scalars for the prefix store, or
        None when there is none; `begin` takes it back."""

    def drop(self, uid: int) -> None:
        """The row left the batch."""

    def describe(self) -> dict: ...


# The keyword a `begin` with `**kwargs` gets: a wrapper written before
# `covered` hands its kwargs on to a `begin` that knows only `tokens`.
KWARGS_KEYWORDS = frozenset({"tokens"})


def begin_takes(proposer: Any, name: str) -> bool:
    """Whether `proposer.begin` takes the keyword `name`: a parameter of
    that name that binds by keyword, or `**kwargs` for `KWARGS_KEYWORDS`."""
    try:
        params = inspect.signature(proposer.begin).parameters.values()
    except (TypeError, ValueError):
        return False
    return any(
        (p.name == name and p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY))
        or (p.kind is p.VAR_KEYWORD and name in KWARGS_KEYWORDS)
        for p in params
    )


# -- the bundled MTP head -------------------------------------------------

NORM_KEYS = (
    "input_layernorm.weight",
    "post_attention_layernorm.weight",
    "q_norm.weight",
    "k_norm.weight",
    "pre_fc_norm_hidden.weight",
    "pre_fc_norm_embedding.weight",
    "norm.weight",
)


class _BoundTrunk(functools.partial):
    """The trunk with a keyword bound; its attributes read the model's."""

    def __getattr__(self, name: str):
        # Dunders stay the partial's own: inspect reads them for the signature.
        if name.startswith("__"):
            raise AttributeError(name)
        return getattr(self.func, name)


def trunk(model: Any) -> tuple[Any, Any, Any]:
    """(inner model returning the post-norm hidden state, lm_head callable,
    embedding) of a checkpoint, wherever its class keeps the text model
    (`layout.text_model`). For a model with hyper-connections (Qwen4 MoE)
    the hidden state is the streams before the final mixer, `hc_count`
    times the hidden size wide, and the head mixes them first."""
    inner, project, embed = _trunk_parts(model)
    mixer = getattr(inner, "hyper_connection_mixer", None)
    if mixer is None:
        return inner, project, embed

    def head(streams):
        return project(mixer(streams))

    return _BoundTrunk(inner, streams=True), head, embed


def projection(model: Any) -> Callable[[mx.array], mx.array]:
    """The trunk's lm_head with the model's logit post-processing, without a
    final mixer: what a head that mixes its own streams projects through."""
    return _trunk_parts(model)[1]


def _trunk_parts(model: Any) -> tuple[Any, Any, Any]:
    text, inner, args = text_model(model)
    if inner is None or args is None or not hasattr(inner, "embed_tokens"):
        raise ValueError(
            f"{type(model).__name__} does not expose a text model with "
            "embed_tokens and a final norm; the speculative path cannot read "
            "its hidden state"
        )
    embed = inner.embed_tokens
    tied = getattr(args, "tie_word_embeddings", None)
    if tied is None:
        tied = getattr(text, "tie_word_embeddings", False)
    if tied:
        linear = embed.as_linear
    elif hasattr(text, "lm_head"):
        linear = text.lm_head
    else:
        raise ValueError(f"{type(model).__name__} has no lm_head")
    # What the model does after the projection - a scale (Granite), a
    # multiplier and a softcap (Muse), a softcap (Gemma) - read from its
    # attributes in the order the families apply them. `check_head` holds
    # this composition to the model's own __call__ at warm-up.
    multiplier = getattr(args, "output_multiplier", None)
    scaling = getattr(text, "logits_scaling", None)
    softcap = getattr(text, "final_logit_softcapping", None)
    if softcap is None:
        softcap = getattr(args, "final_logit_softcapping", None)

    def head(h):
        out = linear(h)
        if multiplier is not None and multiplier != 1.0:
            out = out * multiplier
        if scaling is not None and scaling != 1.0:
            out = out / scaling
        if softcap:
            out = mx.tanh(out / softcap) * softcap
        return out

    return inner, head, embed


def check_head(model: Any, tokens: list[int]) -> None:
    """The trunk's two halves against the model's own forward over `tokens`,
    bit for bit: a family whose logits are post-processed in a way `trunk`
    does not compose would decode plainly under the speculative batch with
    the wrong distribution (sampling, logprobs). Raises before that."""
    inner, head, _ = trunk(model)
    x = mx.array([tokens])
    own = model(x)
    ours = head(inner(x))
    mx.eval(own, ours)
    if own.shape != ours.shape or not mx.array_equal(own, ours).item():
        raise ValueError(
            f"{type(model).__name__}: the model's forward and the trunk's "
            "head disagree on the logits; the speculative path cannot serve "
            "this family until its logit post-processing is composed"
        )


class MTPHead(nn.Module):
    """Qwen3.5/3.8's multi-token-prediction head: fuse (the embedding of the
    token just placed, the trunk's hidden state that placed it) through `fc`,
    one full-attention decoder layer of the trunk's kind with its own KV
    cache, a final norm; the trunk's lm_head reads the result."""

    def __init__(self, args, layer_class):
        super().__init__()
        self.pre_fc_norm_hidden = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        self.pre_fc_norm_embedding = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        self.fc = nn.Linear(args.hidden_size * 2, args.hidden_size, bias=False)
        # The layer index that makes the trunk's DecoderLayer pick attention.
        self.layers = [layer_class(args, layer_idx=args.full_attention_interval - 1)]
        self.norm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)

    def __call__(self, hidden, token_ids, embed, cache):
        e = self.pre_fc_norm_embedding(embed(token_ids))
        h = self.pre_fc_norm_hidden(hidden)
        x = self.fc(mx.concatenate([e, h], axis=-1))
        mask = create_attention_mask(x, cache[0])
        x = self.layers[0](x, mask=mask, cache=cache[0])
        return self.norm(x)


class NextNHead(nn.Module):
    """GLM-4.7 / DeepSeek-V3's NextN head: the trunk's hidden state and the
    embedding of the token just placed, each RMS-normed, fused by `eh_proj`
    (2H -> H), one full decoder layer of the trunk's kind - MoE included -
    with its own KV cache, `shared_head.norm`; `shared_head.head` reads the
    result when the checkpoint ships it, else the trunk's lm_head. The
    fuse puts the embedding first (vLLM `glm4_moe_mtp.py`,
    `deepseek_mtp.py`; the paper writes the pair the other way round) -
    to be held against acceptance on the real package."""

    def __init__(self, args, layer_class, own_embed: bool, own_head: bool):
        super().__init__()
        self.enorm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        self.hnorm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        self.eh_proj = nn.Linear(args.hidden_size * 2, args.hidden_size, bias=False)
        # Past the trunk's layers, so the layer picks the MoE form.
        self.layers = [layer_class(args, layer_idx=args.num_hidden_layers)]
        self.norm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        if own_embed:
            self.embed_tokens = nn.Embedding(args.vocab_size, args.hidden_size)
        if own_head:
            self.head = nn.Linear(args.hidden_size, args.vocab_size, bias=False)

    def __call__(self, hidden, token_ids, embed, cache):
        own = getattr(self, "embed_tokens", None)
        e = self.enorm((embed if own is None else own)(token_ids))
        h = self.hnorm(hidden)
        x = self.eh_proj(mx.concatenate([e, h], axis=-1))
        # An array, as the trunk builds it: an MLA layer masks its scores
        # with mx.where and cannot take the "causal" keyword.
        mask = create_attention_mask(x, cache[0], return_array=True)
        x = self.layers[0](x, mask=mask, cache=cache[0])
        return self.norm(x)


class HyperConnectionHead(nn.Module):
    """Qwen4 MoE's multi-token-prediction head. Its input is the trunk's
    hyper-connection streams before the final mixer (`hc_count` x H): the
    streams RMS-normed and each projected by `fc_hidden`, plus the normed
    embedding of the token just placed through `fc_embedding`, added to
    every stream; one decoder layer of the trunk's attention kind with its
    hyper-connections. It returns its streams, which feed the next chained
    draft; its own mixer merges them for the trunk's lm_head."""

    # A chained draft that held keeps the entry it wrote; only the entries
    # of rejected drafts are trimmed.
    keeps_chain = True

    def __init__(self, args, layer_class, mixer_class, norm_class):
        super().__init__()
        d, eps = args.hidden_size, args.rms_norm_eps
        self.hc = args.hc_count
        self.pre_fc_norm_embedding = norm_class(d, eps=eps)
        # One RMS per stream, as transformers' `MtpLayerHC`: on random weights
        # within 7.2e-7 of it except at tied indexer scores (2026-12-07, M4 Pro 64 GB).
        self.pre_fc_norm_hidden = norm_class(self.hc * d, group_size=d, eps=eps)
        self.fc_embedding = nn.Linear(d, d, bias=False)
        self.fc_hidden = nn.Linear(d, d, bias=False)
        attention = args.layer_types.index("full_attention")
        self.layers = [layer_class(args, layer_idx=attention)]
        self.hyper_connection_mixer = mixer_class(args, use_combine=False)

    def make_cache(self) -> list:
        # The attention's keys and values, then its indexer's.
        return [CacheList(KVCache(), KVCache())]

    def rotated(self) -> list:
        """(index into a snapshot's arrays, rotary module) of each array whose
        rows are rotated: the attention's keys, and the indexer's values, the
        key of the block that ends at each row."""
        attn = self.layers[0].self_attn
        return [(0, attn.rope), (3, attn.indexer.rope)]

    def fuse(self, hidden, token_ids, embed):
        """The layer's input: every stream of `hidden` projected, plus the
        token's projected embedding."""
        e = self.fc_embedding(self.pre_fc_norm_embedding(embed(token_ids)))
        h = self.pre_fc_norm_hidden(hidden)
        h = h.reshape(*h.shape[:-1], self.hc, -1)
        return (self.fc_hidden(h) + e[..., None, :]).reshape(hidden.shape)

    def __call__(self, hidden, token_ids, embed, cache):
        x = self.fuse(hidden, token_ids, embed)
        mask = create_attention_mask(x, cache[0][0])
        return self.layers[0](
            x, mask=mask, conv_mask=None, cache=cache[0], ids=token_ids
        )


def _quant_predicate(bits: int, group_size: int):
    # The fuse (`fc` / `eh_proj`) and the norms stay at model precision, the
    # layer's linears quantize - the pack's own layout (mtplx "cyankiwi"),
    # and int4 measured equal to bf16 in acceptance (2026-09-19,
    # Qwen3.8-27B); a NextN head's own embedding and output head quantize
    # like the layer.
    def predicate(path: str, module):
        if path in ("fc", "eh_proj", "norm") or path.startswith("pre_fc_norm"):
            return False
        if path in ("enorm", "hnorm"):
            return False
        if (path.startswith("layers.") or path in ("embed_tokens", "head")) and hasattr(
            module, "to_quantized"
        ):
            weight = getattr(module, "weight", None)
            if weight is None or weight.shape[-1] % group_size:
                return False  # a width the group does not divide stays as is
            return {"group_size": group_size, "bits": bits}
        return False

    return predicate


def shift_norms(weights: dict) -> dict:
    """HF's Qwen3-Next RMSNorm scales by (1 + w), mlx's by w: every norm of
    the head gets +1. All seven, unconditionally - a per-tensor guess by the
    mean leaves the ones near 1 unshifted and costs ~14 points of acceptance."""
    out = dict(weights)
    for k, v in weights.items():
        if v.ndim == 1 and any(k.endswith(s) for s in NORM_KEYS):
            out[k] = v + 1.0
    return out


_LAYER_PREFIX = re.compile(r"^(?:model\.)?layers\.\d+\.")


def _strip(k: str) -> str:
    """The head's own key: Qwen's `mtp.` prefix or a NextN layer's
    `model.layers.N.` prefix, whichever the checkpoint uses."""
    if "mtp." in k:
        return k.split("mtp.", 1)[1]
    return _LAYER_PREFIX.sub("", k)


def _to_head_form(weights: dict) -> dict:
    """NextN keys into the head module's names: the decoder layer's keys
    under `layers.0.`, `shared_head.norm` as `norm`, `shared_head.head` as
    `head`; the fuse and the embedding keep their names."""
    out = {}
    for k, v in weights.items():
        if k.startswith("shared_head.norm."):
            out["norm." + k[len("shared_head.norm.") :]] = v
        elif k.startswith("shared_head.head."):
            out["head." + k[len("shared_head.head.") :]] = v
        elif k.split(".")[0] in ("enorm", "hnorm", "eh_proj", "embed_tokens"):
            out[k] = v
        else:
            out["layers.0." + k] = v
    return out


def head_form(weights: dict) -> str:
    """What the tensors say the head is: Qwen's `fc`, Qwen4's pair
    `fc_embedding` and `fc_hidden`, or NextN's `eh_proj`."""
    if "fc.weight" in weights:
        return "qwen_mtp"
    if "fc_embedding.weight" in weights and "fc_hidden.weight" in weights:
        return "qwen4_mtp"
    if "eh_proj.weight" in weights:
        return "glm_nextn"
    raise ValueError(
        "the draft head's tensors match no form: no fc.weight (Qwen MTP), no "
        "fc_embedding.weight with fc_hidden.weight (Qwen4 MTP) and no "
        "eh_proj.weight (GLM/DeepSeek NextN)"
    )


def bundled_head_files(
    model_path: Path, verify: bool = True
) -> tuple[list[Path], dict]:
    """The files that hold a checkpoint's MTP head (`bundled_head_names`), each
    of them there, and config.json. `verify`: one that a package manifest
    names is checked against its SHA-256."""
    names, config = bundled_head_names(model_path)
    missing = [name for name in names if not (model_path / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"{model_path} names {missing[0]!r} for its draft head and does not have it"
        )
    mtp = part(read_manifest(model_path), "mtp")
    if verify and mtp:
        verify_part_file(model_path, "mtp", mtp)
    return [model_path / name for name in names], config


def bundled_head_names(model_path: Path) -> tuple[list[str], dict]:
    """Where a checkpoint keeps its MTP head, from its JSON files alone, before
    its weights are there: the package manifest's `parts.mtp.file`, else the
    file `mtp_file` names in config.json (`mtp/weights.safetensors`, optiq's
    `optiq/mtp.safetensors`), else the shards that hold `mtp.*` tensors (a
    base checkpoint). Returns (names, config)."""
    config = read_object(model_path / "config.json")
    mtp = part(read_manifest(model_path), "mtp")
    if mtp:
        # No falling back to mtp_file: the manifest never vouched for those bytes.
        return [mtp["file"]], config
    named = config.get("mtp_file")
    if named:
        return [file_inside(named, "config.json: mtp_file")], config
    index = model_path / "model.safetensors.index.json"
    if index.is_file():
        weight_map = read_object(index).get("weight_map", {})
        if not isinstance(weight_map, dict):
            raise ValueError(f"{index}: weight_map is no object")
        shards = _shards_of(weight_map, "mtp.", index)
        if shards:
            return shards, config
        # A NextN head is the layer past the trunk's last (GLM-4.7,
        # DeepSeek-V3: `num_nextn_predict_layers` of them).
        n = config.get("num_hidden_layers")
        if n is not None and config.get("num_nextn_predict_layers"):
            shards = _shards_of(weight_map, f"model.layers.{n}.", index)
            if shards:
                return shards, config
    raise FileNotFoundError(
        f"{model_path} bundles no draft head: config.json names no mtp_file and "
        "no shard holds mtp.* tensors or a NextN layer"
    )


def _shards_of(weight_map: dict[str, Any], prefix: str, index: Path) -> list[str]:
    shards = [v for k, v in weight_map.items() if k.startswith(prefix)]
    return sorted({file_inside(shard, f"{index}, under {prefix},") for shard in shards})


def _nextn_keys(config: dict, k: str) -> bool:
    n = config.get("num_hidden_layers")
    return n is not None and k.startswith(f"model.layers.{n}.")


# The Qwen4 head's norms stored as `w` for a `1 + w` scale. Named one by
# one: a suffix rule would also take norms a hyper-connection model stores
# as they are (the trunk's `linear_attn.norm`).
HYPER_HEAD_NORMS = (
    "pre_fc_norm_embedding.weight",
    "pre_fc_norm_hidden.weight",
    "layers.0.attn_hyper_connection.hc_norm.weight",
    "layers.0.mlp_hyper_connection.hc_norm.weight",
    "hyper_connection_mixer.hc_norm.weight",
    "layers.0.self_attn.q_norm.weight",
    "layers.0.self_attn.k_norm.weight",
    "layers.0.self_attn.indexer.q_layernorm.weight",
    "layers.0.self_attn.indexer.k_layernorm.weight",
)


def _hyper_connection_head(
    inner, args, weights: dict, quant: dict, shifted: bool
) -> tuple[nn.Module, dict]:
    """Qwen4's head from its stripped tensors, in eval mode, and what /health
    reports of it. ValueError for a tensor no module takes, a module without
    its tensor, or a packing other than the checkpoint states."""
    from mlx_beam._vendor.mlx_lm.models.qwen4_exp.checkpoint import _merge_linears
    from mlx_beam._vendor.mlx_lm.utils import infer_quant_config

    mixer = inner.hyper_connection_mixer
    attention = args.layer_types.index("full_attention")
    head = HyperConnectionHead(
        args,
        type(inner.layers[attention]),
        type(mixer),
        type(mixer.hc_norm),
    )
    weights = dict(weights)
    for hc in ("attn_hyper_connection", "mlp_hyper_connection"):
        p = f"layers.0.{hc}."
        if f"{p}block_inject_weight.weight" in weights:
            down = p + "input_mix_weight_down"
            _merge_linears(weights, [down, p + "block_inject_weight"], target=down)
    if shifted:
        for k in HYPER_HEAD_NORMS:
            if k in weights:
                weights[k] = weights[k] + 1.0
    packings: dict[str, int] = {}
    unpacked: list[str] = []

    def predicate(path: str, module) -> dict | bool:
        if not hasattr(module, "to_quantized"):
            return False
        if f"{path}.scales" not in weights:
            unpacked.append(path)
            return False
        params = infer_quant_config(path, module, weights)
        # What the pack says about itself must be what its tensors are.
        for key in ("bits", "group_size"):
            said = quant.get(key)
            if said is not None and int(said) != params[key]:
                raise ValueError(
                    f"the draft head's {path} is packed at {key} {params[key]}, "
                    f"the checkpoint says {said}"
                )
        packing = f"{params['bits']}/{params['group_size']}"
        packings[packing] = packings.get(packing, 0) + 1
        return params

    nn.quantize(head, class_predicate=predicate)
    head.load_weights(list(weights.items()), strict=True)
    # Its attention takes the sparse path in eval mode only.
    head.eval()
    return head, {
        "packings": packings,
        "unpacked": unpacked,
        "prequantized": bool(packings),
        "norms_shifted": shifted,
    }


def load_bundled_head(
    model: Any, model_path: Path, read: Callable[[Any], None] | None = None
) -> tuple[nn.Module, dict]:
    """The head from the checkpoint's own tensors, in the form the tensors
    (or the manifest's `parts.mtp.form`) say: Qwen's `mtp.*` head, Qwen4's
    or a NextN layer. Quantized as the pack says (the manifest's
    `parts.mtp`, or `mtplx_mtp_quantization`), else int4/64 - a Qwen4 head
    module by module as its tensors are; a Qwen head's norms shifted unless
    the manifest says they already are (`norm_convention` `mlx`), a NextN
    head's never (its RMSNorm is the plain kind). `read` evaluates its weights, None:
    `mx.eval`."""
    text, inner, args = text_model(model)
    files, config = bundled_head_files(model_path)
    manifest = part(read_manifest(model_path), "mtp") or {}
    weights: dict = {}
    for file in files:
        raw = mx.load(str(file))
        mine = {k: v for k, v in raw.items() if "mtp." in k or _nextn_keys(config, k)}
        if mine and not any("mtp." in k for k in mine):
            # NextN tensors in the checkpoint's own names: the trunk's
            # sanitize stacks the experts and splits the latent projection
            # as it does for its own layers, once they sit at a layer index
            # it keeps.
            renamed = {"model.layers.0." + _strip(k): v for k, v in mine.items()}
            mine = text.sanitize(renamed) if hasattr(text, "sanitize") else renamed
        weights.update({_strip(k): v for k, v in mine.items()})
    if not weights:
        raise ValueError(f"{files[0]} holds no draft-head tensors")
    form = head_form(weights)
    if manifest.get("form") not in (None, form):
        raise ValueError(
            f"manifest parts.mtp.form says {manifest['form']!r}, the tensors are "
            f"a {form} head"
        )
    convention = manifest.get("norm_convention", "hf")
    if convention not in ("hf", "mlx"):
        raise ValueError(
            f"manifest parts.mtp.norm_convention must be hf or mlx, got {convention!r}"
        )
    quant = (
        {k: manifest[k] for k in ("bits", "group_size") if k in manifest}
        or config.get("mtplx_mtp_quantization")
        or {}
    )
    if form == "qwen4_mtp":
        mtp = config.get("text_config", config).get("mtp") or {}
        if not isinstance(mtp, dict):
            raise ValueError(
                f"config.json: text_config.mtp is a {type(mtp).__name__}, not an object"
            )
        # Any value but null is refused: the head reads the last layer's streams and
        # takes no setting for them. The value stays out of the start log.
        if mtp.get("mtp_use_hidden_state_from_layer") is not None:
            raise ValueError(
                "config.json: text_config.mtp.mtp_use_hidden_state_from_layer "
                "is set; this draft head reads only the hidden state of the last "
                "layer and takes no value for this setting. If the head reads the "
                "last layer, remove the setting or set it to null; a head that "
                "reads another layer is not supported"
            )
        head, found = _hyper_connection_head(
            inner, args, weights, quant, shifted=convention != "mlx"
        )
        (read or mx.eval)(head.parameters())
        return head, {
            "kind": "mtp",
            "form": form,
            "source": "bundled",
            "files": [str(f.relative_to(model_path)) for f in files],
            **found,
            "own_embedding": False,
            "own_head": False,
            "manifest": bool(manifest),
            "verified": bool(manifest.get("file")) and bool(manifest.get("sha256")),
        }
    if form == "qwen_mtp":
        layer_class = type(inner.layers[args.full_attention_interval - 1])
        head = MTPHead(args, layer_class)
        probe = "layers.0.self_attn.k_proj"
    else:
        weights = _to_head_form(weights)
        layer_class = type(inner.layers[-1])
        head = NextNHead(
            args,
            layer_class,
            own_embed="embed_tokens.weight" in weights,
            own_head="head.weight" in weights,
        )
        probe = next(
            f"layers.0.self_attn.{n}"
            for n in ("q_a_proj", "kv_a_proj_with_mqa", "q_proj")
            if f"layers.0.self_attn.{n}.weight" in weights
        )
    packed = f"{probe}.scales" in weights
    if packed:
        # The packed width says the bits: K / (32 / bits) uint32 per row of
        # a projection that reads the hidden state.
        w = weights[f"{probe}.weight"]
        sc = weights[f"{probe}.scales"]
        bits = 32 * w.shape[1] // args.hidden_size
        group_size = args.hidden_size // sc.shape[1]
        # What the pack says about itself must be what its tensors are.
        for key, found in (("bits", bits), ("group_size", group_size)):
            said = quant.get(key)
            if said is not None and int(said) != found:
                raise ValueError(
                    f"the draft head's tensors are packed at {key} {found}, the "
                    f"checkpoint says {said}"
                )
        nn.quantize(head, class_predicate=_quant_predicate(bits, group_size))
    else:
        # int4 / 64 measured equal to bf16 in acceptance (2026-09-19, 27B);
        # a width 64 does not divide takes the largest group that does.
        default_group = next(
            (g for g in (64, 32, 16, 8) if args.hidden_size % g == 0), 8
        )
        bits = quant.get("bits")
        group_size = quant.get("group_size")
        bits = 4 if bits is None else int(bits)
        group_size = default_group if group_size is None else int(group_size)
    shifted = form == "qwen_mtp" and convention != "mlx"
    if shifted:
        weights = shift_norms(weights)
    head.load_weights(list(weights.items()), strict=True)
    if not packed:
        nn.quantize(head, class_predicate=_quant_predicate(bits, group_size))
    (read or mx.eval)(head.parameters())
    return head, {
        "kind": "mtp",
        "form": form,
        "source": "bundled",
        "files": [str(f.relative_to(model_path)) for f in files],
        "bits": bits,
        "group_size": group_size,
        "prequantized": packed,
        "norms_shifted": shifted,
        "own_embedding": form == "glm_nextn" and hasattr(head, "embed_tokens"),
        "own_head": form == "glm_nextn" and hasattr(head, "head"),
        # Where the bits and norm convention came from: the package's
        # manifest, or the loader's own defaults. "verified" says the head
        # file was hashed against the manifest (bundled_head_files refuses a
        # part without a file, so a hash there was always checked).
        "manifest": bool(manifest),
        "verified": bool(manifest.get("file")) and bool(manifest.get("sha256")),
    }


# Pairs of prompt history the head keeps at most: a prompt longer than this
# is primed from its last HEAD_HISTORY positions on, as a fresh head that
# saw only those (MTPLX keeps the last 8192 from 16k on; the head's
# attention is one layer, its KV 4 KB per pair on the 27B head).
HEAD_HISTORY = 8192
# Pairs queued from plain steps before the head is fed again in one call;
# past this the history restarts from the queue alone.
PENDING_CAP = 512


def _mla(attn) -> bool:
    """Multi-head latent attention (GLM-4.7, DeepSeek-V3) keeps the unrotated
    latent in the cache's keys and the rotated `k_pe` in its values."""
    return hasattr(attn, "kv_a_proj_with_mqa")


def shift_positions(rope, x: mx.array, delta: int) -> mx.array | None:
    """`x`, rows already rotated at one position each, moved by `delta`
    positions: the module's rotation alone, none of the amplitude a YaRN or
    SuScaled module multiplies in on a forward call (the rows carry that
    already). None for a module whose rotation is not a fixed function of
    the position (a dynamic base) or is not known here."""
    if isinstance(rope, nn.RoPE):
        return mx.fast.rope(
            x,
            rope.dims,
            traditional=rope.traditional,
            base=rope.base,
            scale=rope.scale,
            offset=delta,
        )
    if isinstance(rope, (YarnRoPE, Llama3RoPE, ProportionalRoPE)):
        return mx.fast.rope(
            x,
            rope.dims,
            traditional=rope.traditional,
            base=None,
            scale=1.0,
            offset=delta,
            freqs=rope._freqs,
        )
    if isinstance(rope, SuScaledRoPE):
        return mx.fast.rope(
            x,
            rope.dim,
            traditional=False,
            base=None,
            scale=1.0,
            offset=delta,
            freqs=rope._freqs,
        )
    return None


class BundledHeadProposer:
    """The checkpoint's MTP head as proposer. Per row it keeps the head's KV
    cache over the pairs (hidden, next token) the target went through -
    primed over the prompt in the prefill, continued by every plain step
    and every verify - the head's history, worth a third of its acceptance
    (measured 2026-09-19: 2.39 against 2.23 tokens per cycle with and
    without the prompt primed). Pairs the head has not seen yet wait in a
    queue and go in with the next draft's first call, so a cycle costs
    `depth` head calls, no more: one chain per row, B chains per cycle in
    a batch (three drafts for two rows: 27.4 ms row by row against 14.4 ms
    as one batched chain would take, four rows 54.4 ms against 17.2 ms; a
    27B head at 5 bit, 2048 tokens of history, M4 Pro 64 GB, 2026-12-06)."""

    kind = "mtp"
    # Another cap of the queue than PENDING_CAP: the engine sets it under a limit.
    pending_cap: int | None = None

    def __init__(self, model: Any, head: nn.Module, depth: int, info: dict):
        self._inner, self._lm_head, self._embed = trunk(model)
        self.head = head
        own = getattr(head, "head", None)
        if own is not None:
            self._lm_head = own
        mixer = getattr(head, "hyper_connection_mixer", None)
        if mixer is not None:
            # The head's streams feed its next call; its own mixer merges
            # them for the trunk's lm_head.
            project = projection(model)
            self._lm_head = lambda streams: project(mixer(streams))
        make_cache = getattr(head, "make_cache", None)
        self._new_cache = make_cache or (lambda: [KVCache()])
        self._keeps_chain = getattr(head, "keeps_chain", False)
        self.depth = depth
        self.info = info
        self._cache: dict[int, list] = {}
        self._pending: dict[int, tuple[list[mx.array], list[int]]] = {}
        self._chain: dict[int, int] = {}
        # uid -> the hidden state of the last prefilled position, whose
        # partner token comes with the next chunk or the first decode step.
        self._tail: dict[int, mx.array] = {}
        self._prompt_len: dict[int, int] = {}
        # Rows that never draft: the head is not fed for them.
        self._idle: set[int] = set()
        self.primed_pairs = 0
        self.restored = 0

    # -- history --------------------------------------------------------------

    def _queue(self, uid: int, hs: list[mx.array], ts: list[int]) -> None:
        old_h, old_t = self._pending.get(uid, ([], []))
        hs, ts = old_h + hs, old_t + ts
        if len(ts) > (self.pending_cap or PENDING_CAP):
            # Long plain runs (a row beside others): the queue goes into the
            # head now, in one call, so the history stays whole - throwing
            # the cache away would cost a third of the acceptance later.
            self._pending[uid] = (hs, ts)
            self._flush(uid)
            return
        self._pending[uid] = (hs, ts)

    def _flush(self, uid: int):
        """The queued pairs into the head in one call; nothing pending after."""
        hs, ts = self._pending.pop(uid, ([], []))
        if not ts:
            return None
        cache = self._cache.get(uid)
        if cache is None:
            cache = self._cache[uid] = self._new_cache()
        out = self.head(
            mx.concatenate(hs, axis=1),
            mx.array([ts], dtype=mx.int32),
            self._embed,
            cache,
        )
        mx.eval(out, *cache[0].state)
        return out

    def _feed(self, uid: int, hidden: mx.array, tokens: mx.array):
        """Queued pairs first, then these: one head call, its output the
        head's state at the last of them."""
        cache = self._cache.get(uid)
        if cache is None:
            cache = self._cache[uid] = self._new_cache()
        hs, ts = self._pending.pop(uid, ([], []))
        h_in = mx.concatenate([*hs, hidden], axis=1) if hs else hidden
        t_in = (
            mx.concatenate([mx.array([ts], dtype=tokens.dtype), tokens], axis=1)
            if ts
            else tokens
        )
        return self.head(h_in, t_in, self._embed, cache), cache

    def _rotated(self) -> list:
        own = getattr(self.head, "rotated", None)
        if own is not None:
            return own()
        attn = getattr(self.head.layers[0], "self_attn", None)
        return [(1 if _mla(attn) else 0, getattr(attn, "rope", None))]

    def _windowed(self, *arrays, at_least=0):
        """The last HEAD_HISTORY pairs, or `at_least` so many, of a restored history (the keys and
        values of each of the head's caches), as a head that started at the
        window would hold them: the kept rows carry their old rotary
        positions, so each is moved back by the count dropped - the cache
        resumes at the window's length and the relative positions stay what
        they were. Which arrays hold the rotation and how each module
        rotates are read from the head; a layout or a rotary module this
        cannot read keeps the history whole (a wrong position is worse than
        a long history)."""
        pairs = max(HEAD_HISTORY, at_least)
        dropped = arrays[0].shape[2] - pairs
        if dropped <= 0:
            return arrays
        kept = [a[:, :, -pairs:, :] for a in arrays]
        for i, rope in self._rotated():
            rows = kept[i]
            # One position per row, so the move is the same -dropped for all.
            moved = shift_positions(rope, rows.reshape(-1, 1, rows.shape[-1]), -dropped)
            if moved is None:
                logger.warning(
                    "head history kept whole: %s cannot be rewound",
                    type(rope).__name__,
                )
                return arrays
            kept[i] = moved.reshape(rows.shape)
        return tuple(kept)

    def begin(self, uid, prompt_len, snapshot, tokens=None, covered=None):
        self.drop(uid)
        self._prompt_len[uid] = prompt_len
        if snapshot is None:
            return
        window = prompt_len - HEAD_HISTORY
        if covered is None and window > 0:
            # The history can end before the window: its pairs would then
            # join the window's as if no token lay between them.
            logger.warning(
                "head history dropped: begin got no covered position for a "
                "prompt of %d tokens, longer than the window of %d; a begin "
                "that takes covered keeps it where it reaches into the window",
                prompt_len,
                HEAD_HISTORY,
            )
            return
        # A history that ends at or before the window's start lies outside it.
        if covered is not None and covered <= window:
            return
        # (keys, values) of each KV cache of the head's layer, the tail.
        *arrays, tail = snapshot
        if arrays:
            # An answer that paused covers more than its prompt: the window begins
            # where it did.
            since_then = 0 if covered is None else covered - window
            arrays = self._windowed(*arrays, at_least=since_then)
            cache = self._new_cache()
            for c, keys, values in zip(
                getattr(cache[0], "caches", cache),
                arrays[0::2],
                arrays[1::2],
                strict=True,
            ):
                # Distinct array objects: the store's copy must not see the
                # in-place writes the cache makes from here on.
                c.state = (keys[:], values[:], keys.shape[2])
            self._cache[uid] = cache
        if tail is not None:
            self._tail[uid] = tail[:]
        self.restored += 1

    def sit_out(self, uid: int) -> None:
        """The row never drafts: no history for it, none for the store."""
        self.drop(uid)
        self._idle.add(uid)

    def prime(self, uid, hidden, tokens, start):
        if uid in self._idle:
            return
        total = self._prompt_len.get(uid)
        window = 0 if total is None else max(0, total - HEAD_HISTORY)
        n = len(tokens)
        # Pair (tail, tokens[0]) sits at position start - 1; the chunk's own
        # pairs at start .. start + n - 2; the last hidden waits.
        tail = self._tail.pop(uid, None)
        hs, ts = [], []
        if tail is not None and start - 1 >= window:
            hs.append(tail)
            ts.append(int(tokens[0]))
        lo = max(0, window - start)
        if lo < n - 1:
            hs.append(hidden[:, lo : n - 1, :])
            ts.extend(int(t) for t in tokens[lo + 1 :])
        if hs:
            out, cache = self._feed(
                uid, mx.concatenate(hs, axis=1), mx.array([ts], dtype=mx.int32)
            )
            mx.eval(out, *cache[0].state)
            self.primed_pairs += len(ts)
        self._tail[uid] = hidden[:, n - 1 : n, :]

    def follow(self, uid, hidden, token):
        if uid in self._idle:
            return
        tail = self._tail.pop(uid, None)
        if hidden is None:
            hidden = tail
            if hidden is None:
                return  # nothing primed (or the window left it out)
        self._queue(uid, [hidden], [int(token.item())])

    def snapshot(self, uid):
        cache = self._cache.get(uid)
        hs, ts = self._pending.pop(uid, ([], []))
        if ts:
            # Feed the queue so the snapshot is one cache, not a queue too.
            _, cache = self._feed(
                uid, mx.concatenate(hs, axis=1), mx.array([ts], dtype=mx.int32)
            )
        tail = self._tail.get(uid)
        # No pair in the window yet (a chunk before it, or of one token):
        # only the tail.
        if cache is None and tail is None:
            return None
        # Contiguous copies: the tail is a slice of a whole prefill chunk's
        # hidden state, which would otherwise stay alive in the store.
        arrays = [
            mx.contiguous(a)
            for c in ([] if cache is None else getattr(cache[0], "caches", cache))
            for a in c.keys_and_values()
        ]
        arrays.append(None if tail is None else mx.contiguous(tail))
        mx.eval(*[a for a in arrays if a is not None])
        return arrays

    # -- the cycle ------------------------------------------------------------

    def propose(self, uid, hidden, token, choose=None, depth=None):
        depth = self.depth if depth is None else depth
        self._tail.pop(uid, None)
        drafts = []
        out, cache = self._feed(uid, hidden, token[None])
        out = out[:, -1:]
        for i in range(depth):
            logits = self._lm_head(out)[:, -1, :]
            draft = mx.argmax(logits, axis=-1) if choose is None else choose(logits, i)
            drafts.append(draft)
            if len(drafts) == depth:
                break
            out = self.head(out, draft[None], self._embed, cache)
        self._chain[uid] = len(drafts) - 1
        return mx.concatenate(drafts)

    def commit(self, uid: int, hidden: mx.array, tokens: list[int]) -> None:
        if uid in self._idle:
            return
        # Entries of chained drafts that held were fed the head's own streams.
        chained = self._chain.pop(uid, 0)
        kept = min(chained, len(tokens)) if self._keeps_chain else 0
        if chained > kept:
            self._cache[uid][0].trim(chained - kept)
        # Queued without a cache too: a row whose prefill primed nothing can
        # have its first drafts from a lookup.
        if len(tokens) > kept:
            self._queue(uid, [hidden[:, kept:]], list(tokens[kept:]))

    def drop(self, uid: int) -> None:
        self._cache.pop(uid, None)
        self._pending.pop(uid, None)
        self._chain.pop(uid, None)
        self._tail.pop(uid, None)
        self._prompt_len.pop(uid, None)
        self._idle.discard(uid)

    def describe(self) -> dict:
        return {
            **self.info,
            "depth": self.depth,
            "rows_with_history": len(self._cache),
            "primed_pairs": self.primed_pairs,
            "histories_restored": self.restored,
            "history_window": HEAD_HISTORY,
        }

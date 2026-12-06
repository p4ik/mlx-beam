"""The n-gram table of a Qwen4 MoE checkpoint read from its files per
forward instead of held in memory.

The model's n-gram embedding hashes the tokens at hand into one row per
hash head and joins the heads' rows. Here the hashing stays the model's
own code; each head's table is replaced by a stand-in that hands its rows
back, and one level up the rows of all heads are read in one wave and
dequantized with the call the resident `nn.QuantizedEmbedding` makes, so
the result is the resident table's, bit for bit.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from mlx_beam.engine.arrays import reachable
from mlx_beam.engine.layout import text_model
from mlx_beam.engine.records import (
    ReadStats,
    RecordGroup,
    RecordReader,
    Records,
    TensorIndex,
)

ROW_SHARDS = "row shards"
PER_HEAD = "head tables"

# The loader's model packages whose models carry the table.
PACKAGES = ("qwen4_exp",)

# Scales and biases as stored: the dtype the bytes are read as, and the
# MLX dtype they are reinterpreted to (bfloat16 never passes float32).
_FLOATS = {
    "BF16": ("<u2", mx.bfloat16),
    "F16": ("<f2", mx.float16),
    "F32": ("<f4", mx.float32),
}

_KEY = re.compile(
    r"^(?P<prefix>.*?)layers\.(?P<layer>\d+)\.ple\.ple_embedding\.ngram_embedding\."
    r"(?P<rest>.+)$"
)
_SHARD = re.compile(r"^(?:shards\.|shard_)(\d+)\.(weight|scales|biases)$")
_HEAD = re.compile(r"^(\d+)\.(weight|scales|biases)$")
_PARTS = ("weight", "scales", "biases")


class _HeadRows(nn.Module):
    """Stands in for one head's table: hands back the rows it was asked for."""

    def __call__(self, rows: mx.array) -> mx.array:
        return rows[..., None]


class NGramTable:
    """One PLE layer's table on disk: head-local rows in, embeddings out."""

    def __init__(self, records: Records, offsets, *, dims, bits, group_size, scales):
        self.records = records
        self.offsets = np.asarray(offsets, dtype=np.int64)
        self.dims, self.bits, self.group_size = dims, bits, group_size
        self.scales_dtype = scales

    def __call__(self, rows: mx.array) -> mx.array:
        """(..., heads) rows, each local to its head -> (..., heads * dims)."""
        # Converting to NumPy evaluates the hash: the ids reach the host here.
        local = np.array(rows, copy=True).astype(np.int64, copy=False)
        (w, s, b), inverse = self.records.read(local + self.offsets)
        raw, dtype = _FLOATS[self.scales_dtype]
        table = mx.dequantize(
            mx.array(w.view("<u4").astype(np.uint32, copy=False)),
            scales=_floats(s, raw, dtype),
            biases=_floats(b, raw, dtype),
            group_size=self.group_size,
            bits=self.bits,
            mode="affine",
        )
        out = table[mx.array(inverse.astype(np.uint32))]
        return out.reshape(*local.shape[:-1], local.shape[-1] * self.dims)


def _floats(raw: np.ndarray, layout: str, dtype) -> mx.array:
    values = raw.view(layout)
    if dtype == mx.bfloat16:
        return mx.array(values.astype(np.uint16, copy=False)).view(mx.bfloat16)
    return mx.array(values.astype(values.dtype.newbyteorder("="), copy=False))


class StreamedNGramEmbedding(nn.Module):
    """The model's n-gram embedding with its tables on disk. Holds no array
    of the table, so nothing that walks the model can make it resident."""

    def __init__(self, resident: nn.Module, table: NGramTable):
        super().__init__()
        # PLELayer reads it to turn padding into EOS.
        self.eos_token_id = resident.eos_token_id
        resident.ngram_embedding = [_HeadRows() for _ in resident.ngram_embedding]
        self._hash = resident
        self._table = table

    def __call__(self, ids: mx.array, cache=None) -> mx.array:
        return self._table(self._hash(ids, cache))


class NGramStream:
    """What `stream_tables` set up: health and the file descriptors."""

    def __init__(self, reader: RecordReader, tables: dict, layout: str, groups: int):
        self.reader = reader
        self.tables = tables
        self.layout = layout
        self.groups = groups
        # What the engine's evaluation walk reaches under the streamed
        # embeddings, counted at the swap: the hash's constants alone.
        self.held_arrays = 0
        self.held_bytes = 0

    def describe(self) -> dict:
        total = ReadStats()
        for t in self.tables.values():
            s = asdict(t.records.stats)
            total = ReadStats(**{k: getattr(total, k) + v for k, v in s.items()})
        files = {
            s.path
            for t in self.tables.values()
            for g in t.records.groups
            for s in g.sources
        }
        return {
            "layout": self.layout,
            "layers": sorted(self.tables),
            "groups": self.groups,
            "files": len(files),
            "rows": sum(t.records.count for t in self.tables.values()),
            "bytes": sum(t.records.nbytes for t in self.tables.values()),
            "held_arrays": self.held_arrays,
            "held_bytes": self.held_bytes,
            "open_files": self.reader.open_files,
            **asdict(total),
        }

    def close(self) -> None:
        self.reader.close()


def _ple_layers(model) -> dict[int, nn.Module]:
    from mlx_beam._vendor.mlx_lm.models.qwen4_exp.layers import NGramEmbedding

    inner = text_model(model).inner
    out = {}
    for i, layer in enumerate(getattr(inner, "layers", None) or ()):
        ple = getattr(layer, "ple", None)
        if ple is not None and isinstance(ple.ple_embedding, NGramEmbedding):
            out[i] = ple
    return out


def _quantization_map(model_path: Path) -> dict:
    config = json.loads((model_path / "config.json").read_text())
    out = {}
    for key in ("quantization_config", "quantization"):
        entries = config.get(key)
        if isinstance(entries, dict):
            out.update({k: v for k, v in entries.items() if isinstance(v, dict)})
    return out


def _table_tensors(index: TensorIndex, layer: int) -> tuple[str, dict, str | None]:
    """(layout, {group: {part: name}}, name of the scale tensor)."""
    found, prefixes, scale = {}, set(), None
    for name in index.tensors:
        m = _KEY.match(name)
        if m is None or int(m["layer"]) != layer:
            continue
        prefixes.add(m["prefix"])
        rest = m["rest"]
        if rest == "weight_scale":
            scale = name
        elif s := _SHARD.match(rest):
            found.setdefault(ROW_SHARDS, {}).setdefault(int(s[1]), {})[s[2]] = name
        elif h := _HEAD.match(rest):
            found.setdefault(PER_HEAD, {}).setdefault(int(h[1]), {})[h[2]] = name
        else:
            raise ValueError(
                f"{name}: a part of the n-gram table the reader does not know"
            )
    if not found:
        raise ValueError(f"layer {layer} has no n-gram table in the checkpoint's files")
    if len(found) > 1 or len(prefixes) > 1:
        raise ValueError(
            f"layer {layer}: the n-gram table is stored in more than one layout"
        )
    ((layout, groups),) = found.items()
    if sorted(groups) != list(range(len(groups))):
        missing = sorted(set(range(max(groups) + 1)) - set(groups))
        raise ValueError(f"layer {layer}: n-gram table {layout} {missing} are missing")
    return layout, groups, scale


def _check_scale(index: TensorIndex, reader: RecordReader, name: str) -> None:
    t = index[name]
    if t.dtype not in _FLOATS or t.shape != (1,):
        raise ValueError(f"{name} is {t.dtype} {list(t.shape)}, not one float")
    out = np.empty((1, t.nbytes), dtype=np.uint8)
    reader.read([(t.records(), np.array([0]), out)])
    raw, _ = _FLOATS[t.dtype]
    value = out.view(raw)[0, 0]
    if t.dtype == "BF16":
        value = (np.uint32(value) << np.uint32(16)).view(np.float32)
    if float(value) != 1.0:
        raise ValueError(
            f"the n-gram table's weight_scale is {float(value)}, not 1.0: "
            "streaming reads the stored scales and biases as they are"
        )


def _check_heads(ple_embedding, layer, index, groups, layout, qmap) -> dict:
    """The packing every check agrees on, or ValueError naming the first
    that does not: the modules the loader built, the tensors' shapes and
    dtypes in the headers, and the checkpoint's quantization map."""
    heads, sizes = ple_embedding.ngram_embedding, ple_embedding.head_vocab_sizes
    if layout == PER_HEAD and len(groups) != len(heads):
        raise ValueError(
            f"layer {layer}: {len(groups)} head tables for {len(heads)} heads"
        )
    seen = set()
    for h, m in enumerate(heads):
        if not isinstance(m, nn.QuantizedEmbedding):
            raise ValueError(
                f"layer {layer}: head {h}'s table is {type(m).__name__}, "
                "not a quantized table"
            )
        if m.mode != "affine" or m.get("biases") is None:
            raise ValueError(f"layer {layer}: head {h}'s table is {m.mode}, not affine")
        cols, groups_per_row = m.weight.shape[1], m.scales.shape[1]
        seen.add((m.bits, m.group_size, m.dims, cols, groups_per_row, m.scales.dtype))
        if m.weight.shape[0] != sizes[h] or m.weight.dtype != mx.uint32:
            raise ValueError(
                f"layer {layer}: head {h}'s table is not {sizes[h]} packed rows"
            )
    if len(seen) != 1:
        raise ValueError(f"layer {layer}: the heads' tables are packed differently")
    for g, parts in groups.items():
        if set(parts) != set(_PARTS):
            raise ValueError(
                f"layer {layer}: n-gram table part {g} has {sorted(parts)}, "
                f"not the codes, scales and biases of an affine table"
            )
    bits, group, dims, cols, per_row, dtype = seen.pop()
    # A row of whole groups dequantizes alone exactly as inside the table.
    if dims % group or dims // group != per_row or cols * 32 != dims * bits:
        raise ValueError(
            f"layer {layer}: rows of {dims} are not whole groups of {group}"
        )
    for g, parts in groups.items():
        w, s, b = (index[parts[p]] for p in _PARTS)
        count = sizes[g] if layout == PER_HEAD else w.shape[0]
        if w.dtype != "U32" or w.shape != (count, cols):
            raise ValueError(
                f"{w.name} is {w.dtype} {list(w.shape)}, not U32 [{count}, {cols}]"
            )
        for t in (s, b):
            if t.shape != (count, per_row):
                raise ValueError(
                    f"{t.name} has shape {list(t.shape)}, not [{count}, {per_row}]"
                )
            if t.dtype not in _FLOATS or _FLOATS[t.dtype][1] != dtype:
                # The output's dtype is the scales' dtype: it must be the
                # resident table's.
                raise ValueError(
                    f"{t.name} is {t.dtype}; the resident table holds {dtype}"
                )
        entry = qmap.get(w.name[: -len(".weight")])
        if entry is not None and (
            entry.get("bits"),
            entry.get("group_size"),
            entry.get("mode", "affine"),
        ) != (bits, group, "affine"):
            raise ValueError(
                f"{w.name}: the quantization map says {entry}, the tensors and "
                f"the loaded table {bits} bits in groups of {group}"
            )
    # The loader takes every shard to be as long as the first one.
    lengths = {index[parts["weight"]].shape[0] for parts in groups.values()}
    if layout == ROW_SHARDS and len(lengths) > 1:
        raise ValueError(
            f"layer {layer}: the row shards differ in length ({sorted(lengths)} rows)"
        )
    return {"dims": dims, "bits": bits, "group_size": group, "scales": _name(dtype)}


def _name(dtype) -> str:
    return next(k for k, (_, d) in _FLOATS.items() if d == dtype)


def check_family(model_path: str | Path) -> None:
    """ValueError unless the loader builds the model in `model_path` from a
    package with an n-gram table; config.json is all it reads."""
    from mlx_beam._vendor.mlx_lm.utils import model_package

    try:
        config = json.loads((Path(model_path) / "config.json").read_text())
    except (OSError, ValueError) as e:
        raise ValueError(f"--stream-ngram-table: config.json: {e}") from None
    kind = config.get("model_type") if isinstance(config, dict) else None
    if not isinstance(kind, str) or model_package(config) not in PACKAGES:
        named = f"a {kind} checkpoint" if kind else "a checkpoint without a model_type"
        raise ValueError(
            f"--stream-ngram-table: {named} has no n-gram table to stream "
            "(a Qwen4 MoE checkpoint has one)"
        )


def stream_tables(model, model_path: str | Path) -> NGramStream:
    """Replace each n-gram table of a lazily loaded Qwen4 MoE `model` by
    reads from the files in `model_path`. Call it before anything of the
    model is evaluated: the tables the loader built are dropped unread.
    ValueError when the model has no such table, or one the reader cannot
    stream; nothing is replaced then. ValueError too when the model still
    holds the table after the swap; that model is half swapped, not to be
    used."""
    model_path = Path(model_path)
    ples = _ple_layers(model)
    if not ples:
        raise ValueError(
            "the model has no n-gram table to stream (a Qwen4 MoE checkpoint has one)"
        )
    index = TensorIndex(model_path)
    reader = RecordReader(index)
    qmap = _quantization_map(model_path)
    tables, layouts, groups_total = {}, set(), 0
    try:
        for layer, ple in ples.items():
            layout, groups, scale = _table_tensors(index, layer)
            if scale is not None:
                _check_scale(index, reader, scale)
            packing = _check_heads(
                ple.ple_embedding, layer, index, groups, layout, qmap
            )
            sizes = ple.ple_embedding.head_vocab_sizes
            offsets = np.concatenate(([0], np.cumsum(sizes)[:-1]))
            records = Records(
                reader,
                [
                    RecordGroup(tuple(index[groups[g][p]].records() for p in _PARTS))
                    for g in range(len(groups))
                ],
            )
            if records.count < int(offsets[-1] + sizes[-1]):
                raise ValueError(
                    f"layer {layer}: the table holds {records.count} rows, "
                    f"its heads address {int(offsets[-1] + sizes[-1])}"
                )
            tables[layer] = NGramTable(records, offsets, **packing)
            layouts.add(layout)
            groups_total += len(groups)
    except BaseException:
        reader.close()
        raise
    # Held until the walk below: a freed array's id can come back on another.
    built = reachable(
        *(h for ple in ples.values() for h in ple.ple_embedding.ngram_embedding)
    )
    for layer, ple in ples.items():
        ple.ple_embedding = StreamedNGramEmbedding(ple.ple_embedding, tables[layer])
    # The checks' descriptors go back; the first wave opens what it reads.
    reader.close()
    layout = layouts.pop() if len(layouts) == 1 else "mixed"
    stream = NGramStream(reader, tables, layout, groups_total)
    # The engine evaluates every array its walk reaches from the model,
    # private attributes included: none of the tables the loader built, and
    # under the streamed embeddings nothing but the hash's constants.
    held = reachable(*(ple.ple_embedding for ple in ples.values()))
    hashing = {
        id(getattr(ple.ple_embedding._hash, name, None))
        for ple in ples.values()
        for name in ("_mults", "_sizes", "_offsets")
    }
    table = {id(a) for a in built}
    kept = {id(a): a for a in held if id(a) not in hashing}
    kept |= {id(a): a for a in reachable(model) if id(a) in table}
    stream.held_arrays = len(held)
    stream.held_bytes = sum(a.nbytes for a in held)
    if kept:
        raise ValueError(
            f"the n-gram table is still held: {len(kept)} arrays, "
            f"{sum(a.nbytes for a in kept.values())} bytes beside the hash's "
            "constants"
        )
    return stream

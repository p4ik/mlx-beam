"""The n-gram table of a Qwen4 MoE checkpoint read from its files on each
forward, with the same bits as the table held in memory."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from mlx_beam import families
from mlx_beam.engine.arrays import reachable
from mlx_beam.engine.late_rows import LateRows
from mlx_beam.engine.layout import text_model
from mlx_beam.engine.read_ahead import ReadAhead, Wave
from mlx_beam.engine.records import (
    ReadStats,
    RecordGroup,
    RecordReader,
    Records,
    TensorIndex,
)

ROW_SHARDS = "row shards"
PER_HEAD = "head tables"

# Scales and biases as stored: the dtype the bytes are read as, and the
# MLX dtype they are reinterpreted to (bfloat16 never passes float32).
_FLOATS = {
    "BF16": ("<u2", mx.bfloat16),
    "F16": ("<f2", mx.float16),
    "F32": ("<f4", mx.float32),
}

_KEY = re.compile(
    r"^(?P<prefix>.*?)layers\.(?P<layer>\d+)\."
    rf"(?:{'|'.join(map(re.escape, families.ngram_table_paths()))})\."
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
        parts, inverse = self.records.read(local + self.offsets)
        return self.embed(parts, inverse, local.shape)

    def embed(self, parts, inverse: np.ndarray, shape: tuple[int, ...]) -> mx.array:
        """The embeddings of `shape` (..., heads) rows: codes, scales and biases of
        distinct rows, and the place of each row in them."""
        w, s, b = parts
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
        return out.reshape(*shape[:-1], shape[-1] * self.dims)

    def embed_words(self, parts: list[mx.array], shape: tuple[int, ...]) -> mx.array:
        """The embeddings of `shape` (..., heads) rows: the codes, scales and biases
        of every row in turn, as the words that lie in the files."""
        count = math.prod(shape)
        _, dtype = _FLOATS[self.scales_dtype]
        codes, scales, biases = parts
        out = mx.dequantize(
            codes.reshape(count, -1),
            scales=scales.view(dtype).reshape(count, -1),
            biases=biases.view(dtype).reshape(count, -1),
            group_size=self.group_size,
            bits=self.bits,
            mode="affine",
        )
        return out.reshape(*shape[:-1], shape[-1] * self.dims)


def _floats(raw: np.ndarray, layout: str, dtype) -> mx.array:
    values = raw.view(layout)
    if dtype == mx.bfloat16:
        return mx.array(values.astype(np.uint16, copy=False)).view(mx.bfloat16)
    return mx.array(values.astype(values.dtype.newbyteorder("="), copy=False))


_NOT_ITS_ROWS = "the n-gram rows read for a prompt are not those of its tokens"

# Of one row of a prefill call: the tokens before it, its own, and those that follow.
CallRow = tuple[Sequence[int], Sequence[int], Sequence[int]]


@dataclass
class _Call:
    """A prefill call before it runs: its tokens are on the host, so its rows
    are known without a wait for the GPU."""

    # (rows of the batch, tokens, heads), local to their heads.
    rows: np.ndarray
    wave: Wave
    places: np.ndarray
    # Of the numbers of its rows and of the next call's, and of their places.
    nbytes: int
    # No prefill call follows.
    is_last: bool
    # Whether the model hashed its tokens to the same rows; None until it ran.
    is_right: mx.array | None = None


class StreamedNGramEmbedding(nn.Module):
    """The model's n-gram embedding, its tables read from the checkpoint's
    files."""

    def __init__(self, resident: nn.Module, table: NGramTable):
        super().__init__()
        # PLELayer reads it to turn padding into EOS.
        self.eos_token_id = resident.eos_token_id
        resident.ngram_embedding = [_HeadRows() for _ in resident.ngram_embedding]
        self._hash = resident
        self._table = table
        self._ahead = ReadAhead(table.records)
        self._late = LateRows(table.records, table.offsets)
        self._call: _Call | None = None

    def __call__(
        self, ids: mx.array, cache=None, hidden: mx.array | None = None
    ) -> mx.array:
        rows = self._hash(ids, cache)
        call = self._call
        if call is None and hidden is not None and self._late.takes(ids.size):
            # Here no kernel waits: `fed` came back for the step before.
            self._table.records.keep_awake()
            return self._table.embed_words(self._late(rows, hidden), rows.shape)
        if call is None:
            self._late.had_rows()
            return self._table(rows)
        if call.rows.shape[:2] != ids.shape:
            raise RuntimeError(_NOT_ITS_ROWS)
        parts, places = self._ahead.take(call.wave), call.places
        is_mine = np.zeros(len(parts[0]), dtype=bool)
        is_mine[places] = True
        if not is_mine.all():
            # The wave has rows of later calls: they are not dequantized.
            places = (np.cumsum(is_mine) - 1)[places]
            parts = [part[is_mine] for part in parts]
        out = self._table.embed(parts, places.reshape(-1), call.rows.shape)
        call.is_right = mx.array_equal(rows, mx.array(call.rows))
        return mx.depends(out, call.is_right)

    def begin(self, rows: Sequence[CallRow]) -> None:
        """Read the table's rows for a prefill call and for what follows it."""
        n = self._hash.ngram_size - 1
        width = max(len(now) for _, now, _ in rows)
        # The layer turns padding into EOS.
        padded = [
            [*now, *[self.eos_token_id] * (width - len(now))] for _, now, _ in rows
        ]
        now = [
            (before[-n:], own) for (before, _, _), own in zip(rows, padded, strict=True)
        ]
        then = [([*before[-n:], *own][-n:], after) for before, own, after in rows]
        local = self._rows_of([*now, *then])
        offsets = self._table.offsets
        call = local[: len(rows) * width]
        wave, places = self._ahead.want(
            (call + offsets).reshape(-1), (local[len(call) :] + offsets).reshape(-1)
        )
        self._call = _Call(
            call.reshape(len(rows), width, -1),
            wave,
            places,
            local.nbytes + places.nbytes,
            is_last=not any(after for _, _, after in rows),
        )

    def check(self) -> None:
        """RuntimeError when the call got other rows than its tokens have."""
        is_right = self._call.is_right
        if is_right is not None and not is_right.item():
            raise RuntimeError(_NOT_ITS_ROWS)

    def end(self) -> None:
        call, self._call = self._call, None
        if call is not None and call.is_last:
            self._ahead.let_go()

    def _rows_of(self, sequences) -> np.ndarray:
        """(tokens, heads) rows, local to their heads, of the tokens of each (tokens
        before, tokens), one sequence after the other."""
        n = self._hash.ngram_size - 1
        flat, is_asked = [], []
        for before, tokens in sequences:
            flat += [*[self.eos_token_id] * (n - len(before)), *before, *tokens]
            is_asked += [False] * n + [True] * len(tokens)
        # On the CPU: the GPU can still be busy with a decode step.
        with mx.stream(mx.cpu):
            rows = np.array(self._hash(mx.array([flat])))
        return rows[0, np.array(is_asked)].astype(np.int64, copy=False)


class NGramStream:
    """What `stream_tables` set up: health and the file descriptors."""

    def __init__(
        self, reader: RecordReader, embeddings: dict, layout: str, groups: int
    ):
        self.reader = reader
        self.embeddings = embeddings
        self.tables = {layer: e._table for layer, e in embeddings.items()}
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
            "ahead_bytes": self.ahead_bytes,
            "late_rows": self._describe_late(),
            **asdict(total),
        }

    def _describe_late(self) -> dict:
        """Where a decode step waits for its rows, and how long it did."""
        late = [e._late for e in self.embeddings.values()]
        gap = next((rows.gap for rows in late if rows.gap is not None), None)
        return {
            "wait": "kernel" if gap is None else "host",
            "reason": gap,
            "forwards": sum(rows.forwards for rows in late),
            "read_first": sum(rows.read_first for rows in late),
            "looks": sum(rows.looks for rows in late),
        }

    @property
    def ahead_bytes(self) -> int:
        """What the rows take that are read before the model asks for them, with all
        that belongs to it."""
        embeddings = self.embeddings.values()
        calls = [call for e in embeddings if (call := e._call) is not None]
        waves = sum(e._ahead.nbytes for e in embeddings)
        return waves + sum(call.nbytes for call in calls)

    def let_go(self) -> None:
        """No prompt is read any more: ends the reading and frees the rows."""
        for embedding in self.embeddings.values():
            embedding._ahead.let_go()

    def give_back(self, seconds: float) -> None:
        """The prompts go on without the rows read ahead (`ReadAhead.give_back`)."""
        for embedding in self.embeddings.values():
            embedding._ahead.give_back(seconds)

    @contextmanager
    def prefill(self, rows: Sequence[CallRow]) -> Iterator[None]:
        """Holds while the model reads the `rows` of a prefill call: the table's
        rows are read for the whole call at once, and those of the tokens that
        follow while the GPU works on the call."""
        try:
            for embedding in self.embeddings.values():
                embedding.begin(rows)
            yield
            for embedding in self.embeddings.values():
                embedding.check()
        finally:
            for embedding in self.embeddings.values():
                embedding.end()

    def fed(self) -> None:
        """After a decode step is sent off (`LateRows.fed`)."""
        for embedding in self.embeddings.values():
            embedding._late.fed()

    def check(self) -> None:
        """Before a token or a cache of the last step is used (`LateRows.check`)."""
        for embedding in self.embeddings.values():
            embedding._late.check()

    def close(self) -> None:
        for embedding in self.embeddings.values():
            embedding._ahead.close()
            embedding._late.close()
        self.reader.close()


def _ple_layers(model) -> dict[int, nn.Module]:
    inner = text_model(model).inner
    out = {}
    for i, layer in enumerate(getattr(inner, "layers", None) or ()):
        ple = getattr(layer, "ple", None)
        if ple is not None and hasattr(ple.ple_embedding, "ngram_embedding"):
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
            continue
        if s := _SHARD.match(rest):
            layout, group, part = ROW_SHARDS, int(s[1]), s[2]
        elif h := _HEAD.match(rest):
            layout, group, part = PER_HEAD, int(h[1]), h[2]
        else:
            raise ValueError(
                f"{name}: a part of the n-gram table the reader does not know"
            )
        parts = found.setdefault(layout, {}).setdefault(group, {})
        # The loader keeps one of two names by the order the files are listed.
        if part in parts:
            raise ValueError(
                f"layer {layer}: {parts[part]} and {name} name the same part of "
                "the n-gram table"
            )
        parts[part] = name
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
    reader.read([(t.records(), np.array([0]), out, np.array([0]))])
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
    """The packing the loaded modules, the headers and the quantization map
    agree on; ValueError naming the first disagreement."""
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
        raise ValueError(f"config.json: {e}") from None
    kind = config.get("model_type") if isinstance(config, dict) else None
    try:
        has_one = isinstance(kind, str) and families.has_ngram_table(
            model_package(config)
        )
    except (AttributeError, TypeError) as e:
        # Another check names the field; it is no family that is known here.
        raise ValueError(f"config.json: {e}") from None
    if not has_one:
        named = f"a {kind} checkpoint" if kind else "a checkpoint without a model_type"
        raise ValueError(
            f"{named} has no n-gram table to stream " "(a Qwen4 MoE checkpoint has one)"
        )


def has_table(model) -> bool:
    """Whether the loaded model has an n-gram table in memory."""
    return bool(_ple_layers(model))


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
    embeddings = {layer: ple.ple_embedding for layer, ple in ples.items()}
    # The checks' descriptors go back; the first wave opens what it reads.
    reader.close()
    layout = layouts.pop() if len(layouts) == 1 else "mixed"
    stream = NGramStream(reader, embeddings, layout, groups_total)
    # The engine evaluates every array it reaches, also through private names.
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

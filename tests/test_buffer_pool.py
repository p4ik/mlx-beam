"""What the buffer pool of MLX holds while an answer is written: the KV cache
is copied into a new buffer now and then, and the old one stays in the pool
until it is cleared."""

import importlib
import random
from collections import Counter

import mlx.core as mx
import mlx.nn as nn
import pytest

from mlx_beam._vendor.mlx_lm.models.cache import KVCache, RotatingKVCache
from mlx_beam.engine.speculative import SpeculativeGenerationBatch, arm, take_back

# The package exports a function of the same name.
generate = importlib.import_module("mlx_beam._vendor.mlx_lm.generate")
LAYERS, HEADS, DIM, VOCABULARY = 2, 2, 8, 16
BLOCK = 17  # one token and the drafts of a lookup
CACHES = {"full": KVCache, "window": lambda: RotatingKVCache(max_size=1024)}


class KvWriter:
    """What of a model costs KV memory: each call appends its tokens.
    `on_buffer(cache)` hears of the buffer a call finds and leaves."""

    def __init__(self, on_buffer, new_cache):
        self.layers = [nn.Identity() for _ in range(LAYERS)]
        self.on_buffer, self.new_cache = on_buffer, new_cache

    def make_cache(self):
        return [self.new_cache() for _ in self.layers]

    def __call__(self, inputs, cache, **_):
        rows, width = inputs.shape
        new = mx.ones((rows, HEADS, width, DIM), mx.bfloat16)
        logits = mx.zeros((rows, 1), mx.float32)
        if cache[0].keys is not None:
            self.on_buffer(cache)
        for layer in cache:
            keys, _values = layer.update_and_fetch(new, new)
            logits = logits + keys[:, 0, -1:, 0].astype(mx.float32) * 0
        self.on_buffer(cache)
        return mx.broadcast_to(logits[:, None], (rows, width, VOCABULARY))


class Blocks(generate.GenerationBatch):
    """Commits one to BLOCK tokens per row in a block before each plain step."""

    _plain_run = 0

    def rebuilt_bytes(self):
        return SpeculativeGenerationBatch.rebuilt_bytes(self)

    def next(self):
        room = min(
            limit - n
            for limit, n in zip(self.max_tokens, self._num_tokens, strict=True)
        )
        responses = []
        if room > BLOCK + 1:
            block = mx.zeros((len(self.uids), BLOCK), mx.int32)
            _, windows = arm(self.prompt_cache)
            mx.eval(self.model(block, cache=self.prompt_cache))
            kept = [random.randint(1, BLOCK) for _ in self.uids]
            take_back(self.prompt_cache, windows, kept, BLOCK)
            mx.eval(*generate._cache_arrays(self.prompt_cache))
            for row, count in enumerate(kept):
                self.tokens[row] += [0] * count
                self._num_tokens[row] += count
                response = self.Response(self.uids[row], 0, None, None, None, None)
                responses += [response] * count
        return responses + super().next()


@pytest.mark.parametrize(
    "answers", [(4000,), (4000, 4000), (4000, 200, 230, 260)], ids=["1", "2", "4"]
)
@pytest.mark.parametrize("batch_class", [generate.GenerationBatch, Blocks])
@pytest.mark.parametrize("kind", list(CACHES))
def test_the_pool_holds_no_more_than_the_kv_cache(
    kind, batch_class, answers, monkeypatch
):
    """Every new buffer of the cache leaves the one before it in the pool: when
    it grows or is rebuilt, and when a row joins, ends or is cancelled. A buffer
    of a size that is in the pool comes from there. A sliding window that blocks
    rebuild in every cycle has room for the buffers of the cycles beside it."""
    random.seed(1)
    pool, copies, size = Counter(), 0, None

    def on_buffer(cache):
        nonlocal copies, size
        if cache is batch._generation_batch.prompt_cache:
            new = sum(a.nbytes for layer in cache for a in (layer.keys, layer.values))
            if size not in (None, new):
                copies += 1
                pool[size] += 1
                pool[new] -= pool[new] > 0
            size = new

    # Counted, not measured: what MLX holds also depends on when the GPU is done.
    monkeypatch.setattr(generate.mx, "clear_cache", pool.clear)
    monkeypatch.setattr(
        generate.mx, "get_cache_memory", lambda: sum(s * n for s, n in pool.items())
    )
    monkeypatch.setattr(generate, "POOL_FLOOR_PER_ROW", 0, raising=False)
    model = KvWriter(on_buffer, CACHES[kind])
    batch = generate.BatchGenerator(
        model, completion_batch_size=4, generation_batch=batch_class
    )

    def insert(tokens):
        (uid,) = batch.insert(
            [[1] * 700], max_tokens=[tokens], caches=[model.make_cache()]
        )
        return uid

    uids = [insert(n) for n in answers]
    live, steps, worst = set(uids), 0, 0.0
    while live:
        _, responses = batch.next()
        live -= {r.uid for r in responses if r.finish_reason is not None}
        steps += bool(responses)
        if steps == 40 and len(answers) > 2:
            batch.remove(uids[1:2])
            live -= set(uids[1:2])
        if steps == 60:
            live.add(insert(150))
            steps += 1
        cache = batch._generation_batch.prompt_cache
        if live and len(batch._generation_batch):
            held = sum(a.nbytes for layer in cache for a in (layer.keys, layer.values))
            worst = max(worst, generate.mx.get_cache_memory() / held)
    is_rebuilt = kind == "window" and batch_class is Blocks
    assert copies > 2 and worst <= 1 + 6 * is_rebuilt


@pytest.mark.parametrize("rows, floor", [(1, 1 << 30), (2, 1 << 30), (8, 4 << 30)])
def test_a_small_pool_stays(rows, floor, monkeypatch):
    """The buffers a step works with are in it, also beside a small cache, and
    more of them with more rows."""
    cleared, held = [], 0
    monkeypatch.setattr(generate.mx, "clear_cache", lambda: cleared.append(1))
    monkeypatch.setattr(generate.mx, "get_cache_memory", lambda: held)
    batch = generate.BatchGenerator(KvWriter(lambda cache: None, KVCache))
    batch.insert([[1] * 9] * rows, max_tokens=[50] * rows)
    while len(batch._generation_batch) < rows:
        batch.next()
    cleared.clear()
    held = floor
    batch._trim_pool()
    assert not cleared
    held += 1
    batch._trim_pool()
    assert cleared


@pytest.mark.parametrize("batch_class", [generate.GenerationBatch, Blocks])
def test_the_buffers_of_the_cycles_over_a_window_stay(batch_class, monkeypatch):
    """The caches that every cycle builds anew: six times their size stays in
    the pool beside one old copy. Without cycles that is old copies, and goes."""
    cleared, held = [], 0
    monkeypatch.setattr(generate.mx, "clear_cache", lambda: cleared.append(1))
    monkeypatch.setattr(generate.mx, "get_cache_memory", lambda: held)
    monkeypatch.setattr(generate, "POOL_FLOOR_PER_ROW", 0)
    model = KvWriter(lambda cache: None, CACHES["window"])
    batch = generate.BatchGenerator(model, generation_batch=batch_class)
    batch.insert([[1] * 1500], max_tokens=[50], caches=[model.make_cache()])
    while not batch.next()[1]:
        pass
    size = sum(c.nbytes for c in batch._generation_batch.prompt_cache)
    cleared.clear()
    for times in (1, 7, 8):
        held = times * size
        batch._trim_pool()
    assert len(cleared) == (1 if batch_class is Blocks else 2)

"""The trie of the prompt cache against the one of mlx-lm, which has a node for
each token: a store finds, keeps and evicts the same with both."""

import logging
import random
from collections import Counter

import mlx.core as mx
import pytest

from mlx_beam._vendor.mlx_lm.models.cache import ArraysCache, KVCache, PromptTrie
from mlx_beam.engine import persist, token_trie
from mlx_beam.engine.prefix import PrefixStore

LOG = logging.getLogger(__name__)


class PerToken(PromptTrie):
    """mlx-lm's trie; its search answers as ours does."""

    def __init__(self):
        super().__init__()
        # A store knows a key by its list.
        self._lists = {}

    def _as_kept(self, key):
        return self._lists.setdefault(tuple(key), key)

    def add(self, model, tokens, value):
        return self._as_kept(tokens), super().add(model, tokens, value)

    def search(self, model, tokens):
        found = super().search(model, tokens)
        keys = [
            (found.exact, len(tokens)),
            (found.longer, found.common_prefix),
            (found.shorter, len(found.shorter or ())),
        ]
        if found.shorter == found.longer:
            keys.pop()
        return [
            (self._as_kept(k), self.get(model, k), n) for k, n in keys if k is not None
        ]

    def pop_prefixes(self, model, tokens):
        found = super().pop_prefixes(model, tokens)
        return [(self._as_kept(tokens[:n]), value) for n, value in found]


def per_token(size):
    store = PrefixStore(size)
    store._trie = PerToken()
    return store


def turn(length, tag, points, is_hybrid):
    """The caches of `length` tokens and their restore points, marked with `tag`;
    those of a hybrid cannot be trimmed."""
    kv = KVCache()
    kv.update_and_fetch(*[mx.full((1, 1, length, 1), tag)] * 2)
    if not is_hybrid:
        return [kv], {}
    state = ArraysCache(1)
    state[0] = mx.full((1, 1), tag)
    return [kv, state], {p: {1: [mx.full((1, 1), tag + p / 100)]} for p in points}


def holds(store):
    return store.describe(), [
        (key, entry.cache_type, entry.cache[0].keys.max().item(), {*entry.checkpoints})
        for key, entry in store.entries()
    ]


def gives(hit):
    if hit is None:
        return None
    kv, *states = hit.cache
    marks = [kv.offset, kv.keys.max().item(), *(state[0].item() for state in states)]
    return hit.covered, hit.kind, {*hit.checkpoints}, marks


@pytest.mark.parametrize("is_hybrid", [False, True])
@pytest.mark.parametrize("block", [2, 1024])
def test_a_store_finds_keeps_and_evicts_as_with_a_node_for_each_token(
    monkeypatch, tmp_path, block, is_hybrid
):
    monkeypatch.setattr(token_trie, "BLOCK", block)
    rng = random.Random(block)
    seen = Counter()
    for sequence in range(16):
        size, letters = rng.choice([2, 4, 16]), rng.choice([1, 2, 4])
        stores = [per_token(size), PrefixStore(size)]
        known = [[1]]
        for step in range(40):
            start = rng.choice(known)
            start = start[: rng.choice([len(start), rng.randint(1, len(start))])]
            key = start + rng.choices(range(letters), k=rng.randint(0, 6))
            action = rng.choice(["insert"] * 19 + ["fetch"] * 19 + ["evict", "restart"])
            seen[action] += 1
            if action == "insert":
                known.append(key)
                points = {rng.randint(1, len(key)) for _ in range(3)}
                kind = rng.choice(["assistant"] * 4 + ["system"])
                for store in stores:
                    made = turn(len(key), step + 1.0, points, is_hybrid)
                    store.insert("m", list(key), *made, kind)
                    store.insert_prefix("m", list(key), *made, min(points))
            elif action == "fetch":
                old, new = (gives(store.fetch("m", list(key))) for store in stores)
                assert old == new, (known, key)
                seen["hit"] += new is not None
            elif action == "evict":
                assert stores[0].evict_one() == stores[1].evict_one()
            else:
                folder = str(tmp_path / f"{sequence}-{step}")
                persist.save_store(stores[1], folder, "ns", {}, 60.0, 10**12, LOG)
                stores = [per_token(size), PrefixStore(size)]
                for store in stores:
                    persist.load_store(store, folder, "ns", {}, "m", None, LOG)
            assert holds(stores[0]) == holds(stores[1]), (known, key)
    assert min(seen["evict"], seen["restart"]) > 5 and seen["hit"] > 100


def test_a_key_that_is_not_there_is_an_error():
    trie = token_trie.TokenTrie()
    trie.add("m", [1, 2, 3], "a")
    trie.add("m", [1, 2, 4], "b")
    # Beside every key, before the end of one, where two part, and behind one.
    for tokens in ([5], [1], [1, 2], [1, 2, 3, 4], []):
        with pytest.raises(KeyError):
            trie.get("m", tokens)
        with pytest.raises(KeyError):
            trie.pop("m", tokens)
    assert trie.pop("m", [1, 2, 3]) == "a" and trie.get("m", [1, 2, 4]) == "b"

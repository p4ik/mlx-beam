"""The keys of the prompt cache, as a trie of token runs.

Keys that begin alike share a path. A node holds all the tokens up to the next
place where two keys part or one ends, so a search takes a step for each such
place, not for each token.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Hashable
from dataclasses import dataclass, field
from typing import Generic, TypeVar

Value = TypeVar("Value")

# Tokens compared in one step of Python. 128,000 equal ones take 1 ms, and 10 ms one
# by one (2026-12-24, M5 Ultra).
BLOCK = 1024


@dataclass(slots=True)
class _Node(Generic[Value]):
    # The tokens from the node above to this one.
    run: list[int]
    # By the first token of their run, in the order the branches came in.
    children: dict[int, _Node[Value]] = field(default_factory=dict)
    # The key that ends here and its value; None: no key does.
    key: list[int] | None = None
    value: Value | None = None


def shared_tokens(run: list[int], tokens: list[int], start: int = 0) -> int:
    """How many tokens of `run` stand in `tokens` from `start` on."""
    end = min(len(run), len(tokens) - start)
    for i in range(0, end, BLOCK):
        ours = run[i : min(i + BLOCK, end)]
        theirs = tokens[start + i : start + i + len(ours)]
        if ours != theirs:
            pairs = zip(ours, theirs, strict=True)
            return i + next(n for n, (a, b) in enumerate(pairs) if a != b)
    return end


class TokenTrie(Generic[Value]):
    def __init__(self) -> None:
        self._roots: dict[Hashable, _Node[Value]] = defaultdict(lambda: _Node([]))

    def _way(
        self, model: Hashable, tokens: list[int]
    ) -> tuple[list[_Node[Value]], _Node[Value] | None, int]:
        """The nodes that `tokens` pass, the one they part from or end in before
        its end, and how many tokens fit in all."""
        nodes, depth = [self._roots[model]], 0
        while depth < len(tokens):
            node = nodes[-1].children.get(tokens[depth])
            if node is None:
                break
            shared = shared_tokens(node.run, tokens, depth)
            depth += shared
            if shared < len(node.run):
                return nodes, node, depth
            nodes.append(node)
        return nodes, None, depth

    def _way_to_key(self, model: Hashable, tokens: list[int]) -> list[_Node[Value]]:
        nodes, inside, depth = self._way(model, tokens)
        if inside is not None or depth < len(tokens) or nodes[-1].key is None:
            raise KeyError(f"no key of these {len(tokens)} tokens")
        return nodes

    def add(
        self, model: Hashable, tokens: list[int], value: Value
    ) -> tuple[list[int], Value | None]:
        """Returns the key as it is kept, the same list as long as it is there, and
        the value it had before."""
        nodes, inside, depth = self._way(model, tokens)
        node = nodes[-1]
        if inside is not None:
            # The run is cut where the keys part; the upper half takes its place.
            cut = depth - sum(len(n.run) for n in nodes)
            upper = _Node(inside.run[:cut])
            node.children[upper.run[0]] = upper
            inside.run = inside.run[cut:]
            upper.children[inside.run[0]] = inside
            node = upper
        if depth < len(tokens):
            node.children[tokens[depth]] = leaf = _Node(tokens[depth:])
            node = leaf
        before = node.value
        if node.key is None:
            node.key = tokens
        node.value = value
        return node.key, before

    def get(self, model: Hashable, tokens: list[int]) -> Value:
        """Raises KeyError for a key that is not there, as `pop` does."""
        return self._way_to_key(model, tokens)[-1].value

    def pop(self, model: Hashable, tokens: list[int]) -> Value:
        return self._take(self._way_to_key(model, tokens))

    def pop_prefixes(
        self, model: Hashable, tokens: list[int]
    ) -> list[tuple[list[int], Value]]:
        """Takes out the keys that the key `tokens` goes on from: each with its
        value, the shortest first."""
        nodes = self._way_to_key(model, tokens)
        # From the end, where a node that goes changes no node above it.
        found = [
            (nodes[i].key, self._take(nodes[: i + 1]))
            for i in range(len(nodes) - 2, -1, -1)
            if nodes[i].key is not None
        ]
        return found[::-1]

    @staticmethod
    def _take(nodes: list[_Node[Value]]) -> Value:
        """The key at the last of `nodes` goes, and with it every node that no key
        ends at and no two part at."""
        node, value = nodes[-1], nodes[-1].value
        node.key = node.value = None
        if not node.children and len(nodes) > 1:
            nodes = nodes[:-1]
            del nodes[-1].children[node.run[0]]
            node = nodes[-1]
        if node.key is None and len(node.children) == 1 and len(nodes) > 1:
            (below,) = node.children.values()
            below.run = node.run + below.run
            nodes[-2].children[below.run[0]] = below
        return value

    def search(
        self, model: Hashable, tokens: list[int]
    ) -> list[tuple[list[int], Value, int]]:
        """The key of all the tokens, else the shortest that goes on from the
        longest start any key shares with them, of equals one on the newest
        branch, and the longest that they go on from: each with its value and the
        number of tokens it shares."""
        nodes, inside, depth = self._way(model, tokens)
        if not depth:
            return []
        last = nodes[-1]
        if inside is None and depth == len(tokens) and last.key is not None:
            return [(last.key, last.value, depth)]
        nearest, distance, stack = None, 0, [(inside or last, 0)]
        while stack:
            node, below = stack.pop()
            if nearest is not None and below >= distance:
                continue
            if node.key is not None:
                nearest, distance = node, below
            else:
                stack += [(c, below + len(c.run)) for c in node.children.values()]
        found = [(nearest.key, nearest.value, depth)]
        # A start of one token is not worth a second try.
        ends = [n for n in nodes if n.key is not None and len(n.key) > 1]
        if ends and ends[-1] is not nearest:
            found.append((ends[-1].key, ends[-1].value, len(ends[-1].key)))
        return found

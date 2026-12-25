# Copyright © 2023 Apple Inc.
# Adapted from mlx-lm's generate.py at dcbcf78 (MIT; license text in
# mlx_beam/_vendor/mlx_lm/LICENSE). See VENDORED.md, adapted code.

from collections import deque

_LINKS = ("__fail__", "__match__", "__open__")


def _build_trie(sequences):
    """Build an Aho-Corasick trie from the provided sequences

    See https://en.wikipedia.org/wiki/Aho–Corasick_algorithm .
    """
    trie = {}
    for idx, seq in enumerate(sequences):
        node = trie
        try:
            for tok in seq:
                node = node.setdefault(tok, {})
            if node is trie:
                # An empty pattern would make the root match every token.
                continue
            node["__match__"] = (tuple(seq), idx)
        except TypeError:
            node = node.setdefault(seq, {})
            node["__match__"] = ((seq,), idx)

    # BFS to set failure links and propagate matches. (Local) `__open__`: how
    # many of the last characters can still begin a sequence.
    trie["__open__"] = 0
    queue = deque()
    for key, child in trie.items():
        if key in _LINKS:
            continue
        child["__fail__"] = trie
        queue.append((child, 1))
    while queue:
        parent, depth = queue.popleft()
        goes_on = any(key not in _LINKS for key in parent)
        parent["__open__"] = depth if goes_on else parent["__fail__"]["__open__"]
        for key, child in list(parent.items()):
            if key in _LINKS:
                continue
            queue.append((child, depth + 1))
            fail = parent["__fail__"]
            while key not in fail and fail is not trie:
                fail = fail["__fail__"]
            child["__fail__"] = fail[key] if key in fail else trie
            if "__match__" not in child and "__match__" in child["__fail__"]:
                child["__match__"] = child["__fail__"]["__match__"]
    return trie


class TextStateMachine:
    """A state machine that matches decoded text to track state transitions
    (reasoning, tool calling) and strip the matched control sequences from the
    output.

    Transitions are provided as state -> [(text, new_state)]. Matching on text
    rather than token ids is robust to tokenization differences (e.g. a
    marker's trailing ``>`` being merged with the following byte).

    The runtime state carries a buffer holding text that might be part of a
    control sequence. Text is only emitted once it is known not to be part of
    any match.

    Example:

        sm = TextStateMachine(
            transitions={
                "normal": [("<think>", "reasoning"), ("<tool_call>", "tool")],
                "reasoning": [("</think>", "normal")],
                "tool": [("</tool_call>", "normal")],
            },
        )
        state = sm.make_state(initial="normal")
    """

    def __init__(self, transitions=None):
        self._states = {}
        for src, edges in (transitions or {}).items():
            strings, dst = zip(*edges, strict=False) if edges else ([], [])
            self._states[src] = (_build_trie(strings), dst)

    def make_state(self, initial="normal"):
        """Create a fresh runtime state (state_name, trie_node, states, buffer)."""
        if initial not in self._states:
            self._states[initial] = (_build_trie([]), [])
        return (initial, self._states[initial][0], self._states, "")

    @staticmethod
    def step(state, text, plain=None):
        """Consume a chunk of decoded text up to the first control sequence.

        Returns (new_state, the text before it that is safe to show, the
        control sequence or None). What follows a control sequence waits in the
        new state's buffer, and a step without text goes on with it; so does
        text that may begin one. ``plain(text)`` says how many characters at the
        start are text whatever they spell; with it no more is held than can begin
        a sequence.
        """
        s, n, states, held = state
        buf = held + text
        trie, targets = states[s]
        # The node stands behind the held text, or at the root in front of it: what
        # follows a control sequence is not read yet.
        if not held:
            n = trie
        read = 0 if n is trie else len(held)
        safe = 0
        is_text = plain(buf) if plain else 0
        for i, ch in enumerate(buf[read:], read):
            while ch not in n and n is not trie:
                n = n["__fail__"]
            if ch in n:
                n = n[ch]
            match = n.get("__match__")
            if match and i >= is_text:
                start = i + 1 - len(match[0])
                s = targets[match[1]]
                state = (s, states[s][0], states, buf[i + 1 :])
                return state, buf[:start], buf[start : i + 1]
            if n is trie:
                # At the root: no partial match in progress, everything is safe.
                safe = i + 1
        if plain:
            safe = len(buf) - n["__open__"]
        return (s, n, states, buf[safe:]), buf[:safe], None

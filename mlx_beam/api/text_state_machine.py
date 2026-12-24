# Copyright © 2023 Apple Inc.
# Adapted from mlx-lm's generate.py at dcbcf78 (MIT; license text in
# mlx_beam/_vendor/mlx_lm/LICENSE). See VENDORED.md, adapted code.

from collections import deque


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
            if key in ("__fail__", "__match__"):
                continue
            queue.append(child)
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
    def step(state, text):
        """Consume a chunk of decoded text.

        Returns (new_state, emittable_text, current_state_name) where
        emittable_text is the text safe to show (control sequences stripped,
        possible partial matches held back in the buffer).
        """
        state, pieces, s = TextStateMachine.step_pieces(state, text)
        return state, "".join(t for t, kind, _ in pieces if kind == "text"), s

    @staticmethod
    def step_pieces(state, text):
        """Like step, but keeps the released text apart by the state it was
        released in. Returns (new_state, pieces, current_state_name) with
        pieces a list of (text, kind, state_name): kind "text" is text safe
        to show, released while in state_name; kind "marker" is a control
        sequence that matched while in state_name and switched away from
        it. A consumer can tell text held back before a marker (the
        previous state's) from text after it, and give a marker back where
        it was cut. (Local: the assembler routes by piece.)
        """
        s, _, states, buf = state
        buf += text
        trie = states[s][0]
        # The held text is matched again from the root (Local): from the
        # node it already reached, its characters would count twice.
        n = trie
        pieces = []
        # buf[:consumed] has been emitted or discarded; buf[consumed:] pending.
        consumed = 0

        def release(text, kind, state_name):
            if not text:
                return
            if kind == "text" and pieces and pieces[-1][1:] == ("text", state_name):
                pieces[-1] = (pieces[-1][0] + text, "text", state_name)
            else:
                pieces.append((text, kind, state_name))

        for i in range(len(buf)):
            ch = buf[i]
            while ch not in n and n is not trie:
                n = n["__fail__"]
            if ch in n:
                n = n[ch]

            match = n.get("__match__")
            if match is not None:
                match_start = i + 1 - len(match[0])
                release(buf[consumed:match_start], "text", s)
                release("".join(match[0]), "marker", s)
                consumed = i + 1
                s = states[s][1][match[1]]
                if s is None:
                    return (s, None, states, buf[consumed:]), pieces, s
                trie = states[s][0]
                n = trie
            elif n is trie:
                # At the root: no partial match in progress, everything is safe.
                release(buf[consumed : i + 1], "text", s)
                consumed = i + 1

        return (s, n, states, buf[consumed:]), pieces, s

    @staticmethod
    def flush(state):
        """Emit the remaining buffer (use on finish_reason="length")."""
        s, _, states, buf = state
        trie = states[s][0] if s is not None else None
        return (s, trie, states, ""), buf, s

    @staticmethod
    def discard(state):
        """Drop the remaining buffer (use on finish_reason="stop")."""
        s, _, states, _ = state
        trie = states[s][0] if s is not None else None
        return (s, trie, states, ""), s

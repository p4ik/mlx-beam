"""The reasoning budget: how many tokens the think block may take, and the
close that is forced when it runs out.

The generator samples one step ahead of what Python has seen, so a decision
taken on the token just observed reaches the logits two tokens later. The
tracker arms early enough for that, and the processor guards on the device
against a block the model closed by itself in between.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import mlx.core as mx

from mlx_beam.engine.utf8 import UTF8Table


class ContextTooLong(ValueError):
    """Prompt plus the room the answer needs do not fit the model's context."""


def refuse_above(cap: int | None, prompt_tokens: int) -> None:
    if cap is not None and prompt_tokens > cap:
        raise ContextTooLong(
            f"prompt ({prompt_tokens} tokens) exceeds max_prompt_tokens ({cap})"
        )


@dataclass(frozen=True)
class NextHead:
    """What holds behind a forced close that leaves the head of the next message
    to the model. The budget is spent there: a head that opens another block is
    let in and closed at its end."""

    # `label_means_reasoning` there: it can say so of a head that opens no block
    # elsewhere.
    reasons: Callable[..., bool]
    # Closes that block. It holds the answer's head, so no third block follows.
    close: tuple[int, ...]
    # Tokens of the usual head of such a block, from the opener to the label's
    # end; the model can write a longer form.
    tokens: int


@dataclass(frozen=True)
class ReasoningLimits:
    """The think markers as token ids and the budget for this request."""

    start: tuple[int, ...]
    end: tuple[int, ...]
    # The sequence forced at the budget, as the model was trained to close.
    close: tuple[int, ...]
    # The prompt ends inside an open block (the template put the marker there).
    seeded: bool = False
    # Reasoning tokens allowed, markers and close included; None: no budget.
    max_tokens: int | None = None
    # Families whose opener is followed by a label (Harmony's channel,
    # Muse's recipient): the reasoning label in the forms the vocabulary
    # writes it (these the opener mask cuts; the first is the canonical
    # one), and the tokens that end a label. An opener whose label is
    # another (the answer's channel, a tool's name) does not open a block.
    labels: tuple[tuple[int, ...], ...] = ()
    label_end: tuple[int, ...] = ()
    # Whether a label the model wrote means reasoning - the API's routing,
    # so the budget counts exactly what the API shows as reasoning (a label
    # with stray whitespace too); without it, only `labels` do.
    # A recipient written ahead of the opener comes with it (`message`).
    label_means_reasoning: Callable[..., bool] | None = None
    # Whether the opener is masked once no block fits; False for a family
    # whose block is closed at once instead and counts nothing (Gemma 4's
    # channel, whose model writes the head without a masked opener). An
    # opener of several tokens without a label is never masked.
    mask_opener: bool = True
    # A family whose textual opener is the frame's (Muse's ` to=` right
    # after `<|start|>assistant`): the frame's tokens, and whether the
    # prompt ends with them, so the opener may be the first token.
    frame: tuple[int, ...] = ()
    at_frame: bool = False
    # A family that names its reasoning in the head of a message of its own;
    # Harmony: while the prompt leaves that head to the model.
    head_to_come: bool = False
    # What begins a message: it ends a block the model left open, and what
    # stands between it and the opener is the head's too (Harmony's recipient).
    message: tuple[int, ...] = ()
    # A block without a label opens only ahead of the answer: whether a token
    # writes a text that is none (whitespace). None: it opens anywhere.
    is_blank: Callable[[int], bool] | None = None
    # The prompt ends in the answer's text.
    answered: bool = False
    # Whether the opener itself is a reasoning token: a marker (`<|channel|>`)
    # is, a textual opener the assembler holds as a prefix (` to`) is not -
    # the budget counts what usage.reasoning_tokens counts.
    opener_counted: bool = True
    # Frame family: whether the head written so far can still be an opener
    # (` to` followed by `=`); None never aborts a head.
    head_may_open: Callable[[tuple[int, ...]], bool] | None = None
    # The tool-call opener as ids, when the automaton leaves a block at it
    # (tools on offer, a family with a marker of its own); the block ends
    # there for the budget too.
    tool_start: tuple[int, ...] = ()
    # What begins and ends a call in the answer, for a family whose block has no
    # label: right behind the call a block can open again.
    call_start: tuple[int, ...] = ()
    call_end: tuple[int, ...] = ()
    # The label the prompt holds after the opener, when it ends inside one
    # the budget reads; the budget starts in that head and pays nothing for it.
    head: tuple[int, ...] | None = None
    # Where each token leaves a UTF-8 character open: a forced close waits
    # until the character is whole. None: no token leaves one open.
    utf8: UTF8Table | None = None
    # Where `close` ends before the head of the next message; None: it holds
    # the answer's head.
    next_head: NextHead | None = None


def budget(
    max_context: int | None,
    prompt_tokens: int,
    max_tokens: int,
    min_response_tokens: int,
) -> tuple[int, int | None]:
    """(completion cap, reasoning cap) for one request.

    A small client limit is served as it is; only a context that cannot hold
    the reserve the answer needs is refused. The reasoning cap is None when
    nothing bounds it, 0 when the answer needs all the room there is."""
    completion_cap = max_tokens
    if max_context:
        available = max_context - prompt_tokens
        requested_reserve = min(min_response_tokens, max_tokens)
        if available < max(1, requested_reserve):
            raise ContextTooLong(
                f"prompt ({prompt_tokens} tokens) leaves {max(0, available)} of "
                f"the context ({max_context}); the answer needs "
                f"{max(1, requested_reserve)}"
            )
        completion_cap = min(max_tokens, available)
    if not min_response_tokens:
        return completion_cap, None
    return completion_cap, completion_cap - min(min_response_tokens, completion_cap)


def _end_index(limits: ReasoningLimits) -> int:
    end = limits.end
    return next(
        (
            i
            for i in range(len(limits.close) - len(end) + 1)
            if limits.close[i : i + len(end)] == end
        ),
        len(limits.close) - len(end),
    )


def close_counted(limits: ReasoningLimits) -> int:
    """Tokens of the close that still count as reasoning: everything before
    the end marker's last token, since only that one leaves the block."""
    return _end_index(limits) + len(limits.end) - 1


def close_tail(limits: ReasoningLimits) -> int:
    """Tokens the forced close spends after the block: the marker's last
    token and what follows it."""
    return len(limits.close) - close_counted(limits)


def wait_reserve(limits: ReasoningLimits) -> int:
    """Tokens the reasoning may go over its budget before a forced close:
    the model finishes a character it began, or a tool opener it began up
    to the last token, which leaves the block and counts nothing."""
    character = limits.utf8.reserve if limits.utf8 is not None else 0
    return max(character, len(limits.tool_start) - 2)


def second_block(limits: ReasoningLimits) -> int:
    """Tokens of a block the model opens right behind the close: its usual head
    and the close that follows at once. None of them counts as reasoning."""
    after = limits.next_head
    return 0 if after is None else after.tokens + len(after.close)


def outside_budget(limits: ReasoningLimits) -> int:
    """Tokens a block spends that are neither reasoning nor answer: an
    opener the budget does not count, unless the prompt holds it, the
    close's tail, the tokens the model may write before the close
    (`wait_reserve`) and a `second_block`. The answer's reserve begins after
    them."""
    opener = 0 if limits.opener_counted or limits.seeded else len(limits.start)
    spent = opener + close_tail(limits) + wait_reserve(limits)
    return spent + second_block(limits)


def head_end(limits: ReasoningLimits) -> int:
    """Tokens that end a head the prompt stops in."""
    return len(limits.label_end) if limits.head is not None else 0


def close_cost(limits: ReasoningLimits) -> int:
    """Tokens from a block the prompt opened to the answer, at the least: the
    label's end when the prompt stops in the head, and the close, with the
    answer's head also where the model writes that itself."""
    after = limits.next_head
    return head_end(limits) + len(limits.close if after is None else after.close)


def most_close_cost(limits: ReasoningLimits) -> int:
    """The same with a `second_block`, for the reserve."""
    return head_end(limits) + len(limits.close) + second_block(limits)


def entry_cost(limits: ReasoningLimits) -> int:
    """What a block costs before its first free token: the opener when it
    counts, and for a labelled family the shortest head with its end -
    Harmony's header is three counted tokens, Muse's two, the channel's one."""
    cost = 1 if limits.opener_counted else 0
    if limits.labels:
        return cost + len(limits.labels[0]) + len(limits.label_end)
    if limits.label_end:
        return cost + 1 + len(limits.label_end)
    return cost


def min_block(limits: ReasoningLimits) -> int:
    """The smallest budget that admits a block with the canonical head:
    entry, one free token, the counted part of the close. A longer form of
    the head (Muse's `=` `self`) leaves no free token at this budget."""
    return entry_cost(limits) + 1 + close_counted(limits)


def _means_reasoning(
    limits: ReasoningLimits,
    label: tuple[int, ...],
    ahead: tuple[int, ...] = (),
    verdict: Callable[..., bool] | None = None,
) -> bool:
    verdict = verdict or limits.label_means_reasoning
    if verdict is not None:
        return verdict(label, ahead) if ahead else verdict(label)
    return label in limits.labels


def opens_block(limits: ReasoningLimits) -> bool:
    """The prompt leaves a think block to close: it ends inside one, or
    inside a head that means reasoning as far as the prompt wrote it. A
    head that is the answer's or a tool's has nothing to close."""
    if not limits.seeded:
        return False
    if limits.head is None or not limits.label_end:
        return True
    return _means_reasoning(limits, limits.head)


def _advance(seq: tuple[int, ...], pos: int, token: int) -> int:
    """Tokens of `seq` matched after `token`, `pos` before; `len(seq)` when
    the token completed it."""
    if token == seq[pos]:
        return pos + 1
    # Fall back to the longest prefix the recent tokens still match, so a
    # marker whose prefix repeats (7 7 9 fed 7 7 7 9) is not missed.
    window = seq[:pos] + (token,)
    return next(
        (k for k in range(min(pos, len(seq) - 1), 0, -1) if window[-k:] == seq[:k]),
        0,
    )


# Modes of the call before the close (ThinkingBudget._mode) and the model's
# token where any is its own (ThinkingBudget._mine).
_DECIDE = 0
_ANY = -1


class _Matcher:
    """Advances through a token sequence; True when the last token completed it."""

    def __init__(self, sequence: Sequence[int]):
        self._seq = tuple(sequence)
        self._pos = 0

    def feed(self, token: int) -> bool:
        if not self._seq:
            return False
        self._pos = _advance(self._seq, self._pos, token)
        if self._pos == len(self._seq):
            self._pos = 0
            return True
        return False

    @property
    def matched(self) -> int:
        """Tokens of the sequence seen so far, in order."""
        return self._pos


class ThinkingBudget:
    """Per-request: the logits processor the generator calls each step, and
    the tracker the engine feeds with every token as it becomes known.

    The budget is a hard cap for single- and multi-token markers: the opener
    is masked when the remaining allowance could not hold a block, a close
    the model starts on its own is completed rather than second-guessed, and
    a forced close disarms so a reopened block is judged afresh. A family
    whose opener is plain text (Muse's ` to=`) reads it right after the
    message's frame only and judges the head at its end. It counts what the
    API's usage counts: the head after the opener, the block, the counted
    part of the close."""

    def __init__(self, limits: ReasoningLimits):
        self.limits = limits
        self._state = "reasoning" if limits.seeded else "normal"
        self._start = _Matcher(limits.start)
        self._end = _Matcher(limits.end)
        self._tool = _Matcher(limits.tool_start)
        self._label_end = _Matcher(limits.label_end)
        self._label: list[int] = []
        # A head the prompt began: what of it the prompt wrote (not counted),
        # and that no mask could keep it out.
        self._head_paid = 0
        self._seeded_head = False
        # A frame family: the window in which the opener is the frame's -
        # open at the frame, shut by the first token that is no opener.
        self._frame = _Matcher(limits.frame)
        self._window = limits.at_frame
        self._message = _Matcher(limits.message)
        # The head's tokens ahead of its opener; None: the message has text.
        self._ahead: list[int] | None = [] if limits.head_to_come else None
        # Whether the answer has begun: an opener behind it is its text.
        self._answered = limits.answered
        self._call_start = _Matcher(limits.call_start)
        self._call_end = _Matcher(limits.call_end)
        self._in_call = False
        # Set while the label written so far means reasoning and its header
        # leaves no room for the free token the arming counts on (a form
        # longer than the canonical one): the step that ends the label
        # forces the close at once, decided in the graph (observe is a
        # step behind the logits, the label's end is not known to it yet).
        self._close_on_end = False
        self._label_end_ids = mx.array(limits.label_end or (0,), dtype=mx.int32)
        self.reasoning_tokens = 0
        self.thinking_truncated = False
        # Set by observe(): the token just seen came from the force queue,
        # or belongs to a block the budget closed at once (suppressed).
        self.last_forced = False
        self.last_suppressed = False
        # Progress through a block, every token seen (opener, head, content,
        # the counted part of the close) whether the block counts or not:
        # the force queue runs on it, the budget on reasoning_tokens.
        self._seen = 0
        # Set at the opener of a block the budget has no room for and does
        # not mask (_masks False): closed at once, counted nothing.
        self._suppressed = False
        # The free token began the end marker itself: the queue stood down.
        self._natural = False
        # Bytes of a character left open after the last token observed.
        self._missing = 0
        # Before the close (observe is a step behind the logits): how the
        # next call decides - None: the queue goes on; _DECIDE: wait for a
        # character, follow an opener or begin the close; m: the model took
        # the opener's token m or the close began - and the token of the
        # call in flight that is the model's own (_ANY: whichever it is).
        self._mode: int | None = None
        self._mine: int | None = None
        # Forced tokens, consumed by the processor one per step, and the
        # alternative when the free token already began the end marker: the
        # rest of that marker, then the model goes on by itself.
        self._queue: tuple[int, ...] = ()
        # Whether the queue leaves the next head to the model, and whether the
        # head that the model writes is that one.
        self._leaves_head = False
        self._behind_close = False
        # Set at arming: the marker token the free token would have to be
        # for the model's own close to count, and the rest of the marker.
        self._guard = limits.end[0] if limits.end else -1
        self._cont = tuple(limits.end[1:])
        self._pos = 0
        self._armed_at: int | None = None
        # Tokens sampled before the force reaches the logits: one when armed
        # from an observation, none when armed before the first step.
        self._free = 0
        # Lazy scalar: the model began the close itself on the free token.
        self._closed = None
        # The opener's tokens on the device, -1 for a whole one, and where a
        # step may go on with it (not where its token is also the close's first).
        tool = tuple(limits.tool_start)
        self._tool_ids = mx.array(list(tool) + [-1], dtype=mx.int32)
        self._shared: set[int] = set()
        self._step_mask = mx.array([False] * (len(tool) + 1))
        self._close_counted = close_counted(limits)
        self._min_block = min_block(limits)
        # The opener's share of a head; observe books opener and head together.
        self._opener_cost = 1 if limits.opener_counted else 0
        if limits.seeded and limits.head is not None and limits.label_end:
            # The prompt ends inside a head: read on from there, as the
            # assembler does, and judge the head at its end.
            self._state = "label"
            self._label = list(limits.head)
            for token in limits.head:
                self._label_end.feed(token)
            self._head_paid = self._opener_cost + len(limits.head)
            self._seeded_head = True
        self._one_hot: dict[int, mx.array] = {}
        # What the mask cuts to keep a block from forming: the opener's last
        # token - or, for a family whose opener is shared by every channel
        # (Harmony's <|channel|>), the reasoning label's first token after
        # it, so the answer's and a tool's channel stay open.
        cut = tuple(limits.start)
        if limits.labels:
            cut += tuple(limits.labels[0][:1])
        self._cut = cut
        self._cut_prefix = mx.array(cut[:-1], dtype=mx.int32)
        # The token cut, in every form the label takes (` analysis` is one
        # token next to `analysis`; masking one would hand the model the other).
        self._cut_last = tuple(
            sorted({label[0] for label in limits.labels if label} or {cut[-1]})
        )
        # A mask on an opener of several tokens without a label would leave
        # the tokens before the cut as text: that opener comes through and
        # its block is closed at once instead.
        self._masks = limits.mask_opener and (
            len(limits.start) == 1 or bool(limits.labels)
        )
        # While set, the opener cannot complete: no block fits any more.
        self._block = False
        # Tokens of the close's tail still to come after the end marker.
        self._closing = 0
        limit = limits.max_tokens
        if limit is None:
            return
        if self._state == "reasoning":
            if limit <= self._close_counted + 1:
                # Below this the observe-and-arm path cannot land exactly;
                # force from the first token instead and stay under the budget.
                self._arm(free=0)
            return
        self._gate_opener()
        if self._state == "label":
            self._close_on_end = self._header_overruns()

    # -- the generator's side -----------------------------------------------

    def __call__(self, context: mx.array, logits: mx.array) -> mx.array:
        shape, vocab = logits.shape, logits.shape[-1]
        if self._block and (self._ahead or not self._behind_close):
            logits = self._mask_opener(context, logits, vocab)
        if self._close_on_end and self._pos >= len(self._queue):
            ends = self._ends_label(context)
            if ends is not None:
                forced = self._forced(self.limits.close[0], vocab, logits.dtype)
                logits = mx.broadcast_to(mx.where(ends, forced, logits), shape)
        if self._pos < len(self._queue):
            unforced = logits
            if self._closed is None:
                self._closed = context[-1] == self._guard
            if self._mode is None:
                logits = self._close_at(self._pos, unforced, vocab)
                self._pos += 1
            elif self._mode == _DECIDE:
                logits = self._decide(context, unforced, vocab)
            else:
                logits = self._follow(context, unforced, self._mode, vocab)
            logits = mx.broadcast_to(logits, shape)
        return logits

    def _close_at(self, k: int, unforced: mx.array, vocab: int) -> mx.array:
        """The close's token `k`, or the rest of the marker the model began."""
        if k >= len(self._queue):
            return unforced
        forced = self._forced(self._queue[k], vocab, unforced.dtype)
        if k < len(self._cont):
            # The model started the marker: finish it, do not double it.
            other = self._forced(self._cont[k], vocab, unforced.dtype)
            return mx.where(self._closed, other, forced)
        return mx.where(self._closed, unforced, forced)

    def _decide(self, context: mx.array, unforced: mx.array, vocab: int) -> mx.array:
        """The call after the model's own token: it finishes a character it
        began, goes on with a tool opener while the opener's next token is
        its first choice, makes the call; else the close begins."""
        close = self._close_at(0, unforced, vocab)
        logits = close
        tool = self.limits.tool_start
        if tool:
            at = self._matched_after(context[-1])
            step = self._step(unforced, self._tool_ids[at], close, vocab)
            step = mx.where(self._step_mask[at], step, close)
            logits = mx.where(at == len(tool), unforced, step)
        if self.limits.utf8 is not None:
            logits = self._wait_for_character(context, unforced, logits, vocab)
        return logits

    def _follow(
        self, context: mx.array, unforced: mx.array, at: int, vocab: int
    ) -> mx.array:
        """The call after an opener step: the model took the opener's token
        `at` and goes on with it, or the close began and goes on."""
        tool = self.limits.tool_start
        close = self._close_at(0, unforced, vocab)
        if at + 1 == len(tool):
            went_on = unforced
        elif self._step_ok(at + 1):
            went_on = self._step(unforced, tool[at + 1], close, vocab)
        else:
            went_on = close
        took = context[-1] == tool[at]
        return mx.where(took, went_on, self._close_at(1, unforced, vocab))

    def _step(
        self, unforced: mx.array, want: int | mx.array, close: mx.array, vocab: int
    ) -> mx.array:
        """The opener's next token where it is the model's first choice: a
        token the model only ranks lower is not written for it."""
        first = mx.argmax(unforced, axis=-1, keepdims=True) == want
        token = mx.where(mx.arange(vocab) == want, 0.0, -mx.inf)
        return mx.where(first, token.astype(unforced.dtype), close)

    def _step_ok(self, at: int) -> bool:
        tool = self.limits.tool_start
        return 0 < at < len(tool) and tool[at] not in self._shared

    def _matched_after(self, token: mx.array) -> mx.array:
        """The opener's tokens matched after `token`, on the device."""
        tool, matched = self.limits.tool_start, self._tool.matched
        at = mx.array(0, dtype=mx.int32)
        for t in set(tool):
            at = mx.where(token == t, _advance(tool, matched, t), at)
        return at

    def _wait_for_character(self, context, unforced, logits, vocab: int):
        """The close begins only after a whole character: while the last
        token leaves one open, the model may only continue it."""
        table = self.limits.utf8
        need = table.need_row(self._missing, vocab)[context[-1]]
        allowed = mx.where(
            need == 1,
            table.wait(1, vocab),
            mx.where(need == 2, table.wait(2, vocab), table.wait(3, vocab)),
        )
        waiting = mx.where(allowed, unforced, -mx.inf)
        return mx.where(need > 0, waiting, logits)

    def _forced(self, token: int, vocab: int, dtype) -> mx.array:
        return mx.where(self._hot(token, vocab), 0.0, -mx.inf).astype(dtype)

    def _hot(self, token: int, vocab: int) -> mx.array:
        hot = self._one_hot.get(token)
        if hot is None:
            hot = self._one_hot[token] = mx.arange(vocab) == token
        return hot

    def _hot_any(self, tokens: tuple[int, ...], vocab: int) -> mx.array:
        hot = self._one_hot.get(tokens)
        if hot is None:
            hot = self._hot(tokens[0], vocab)
            for token in tokens[1:]:
                hot = hot | self._hot(token, vocab)
            self._one_hot[tokens] = hot
        return hot

    def _ends_label(self, context: mx.array):
        """Lazy: the context ends with the label's end sequence."""
        n = len(self.limits.label_end)
        if not n or context.shape[-1] < n:
            return None
        return mx.all(context[-n:] == self._label_end_ids)

    def _mask_opener(self, context: mx.array, logits: mx.array, vocab: int):
        cut = self._cut
        last = self._hot_any(self._cut_last, vocab)
        if len(cut) == 1:
            return mx.where(last, -mx.inf, logits)
        # A labelled opener is cut at the label's first token, once the
        # opener is in place: the other channels stay open.
        n = len(cut) - 1
        if context.shape[-1] < n:
            return logits
        prefix = mx.all(context[-n:] == self._cut_prefix)
        return mx.where(prefix & last, -mx.inf, logits)

    # -- the engine's side --------------------------------------------------

    def observe(self, token: int, finish_reason: str | None) -> None:
        """One generated token, in order; called after the generator returned it."""
        self._follow_pre_phase(token)
        self.last_forced = self._is_forced(token)
        # This token's flag: the block state on entry, or a block suppressed
        # in this very call. _disarm clears the state later in the call, so
        # the close's last token still carries the flag.
        self.last_suppressed = self._suppressed
        if self._closing:
            # The close's tail after the end marker (a line break, or the
            # answer's opener for a family that closes by opening it): the
            # queue keeps forcing it, the arming ends with its last token.
            self._closing -= 1
            if self._closing == 0:
                self._disarm()
                if self._leaves_head:
                    self._begin_message()
                    self._behind_close = True
        elif self._state == "reasoning":
            if self._end.feed(token):
                self._state = "normal"
                self._tool = _Matcher(self.limits.tool_start)
                if self._armed_at is not None:
                    # Before this count the close came from the model itself
                    # (finished by the force, at most); from it on it was forced.
                    forced = self._seen >= (
                        self._armed_at + self._free + self._close_counted
                    )
                    if not self._suppressed:
                        self.thinking_truncated |= forced
                    # The marker's last token was this one; the rest of the
                    # close follows from the queue.
                    tail = len(self._queue) - self._close_counted - 1
                    if tail > 0 and not self._natural:
                        self._closing = tail
                    else:
                        self._disarm()
            elif self._tool.feed(token):
                self._leave_block()
                self._in_call = bool(self.limits.call_end)
            elif self._message.feed(token):
                self._leave_block()
                self._begin_message()
            else:
                self._count(1)
                self._gate_opener()
                self._maybe_arm()
        elif self._state == "label":
            # The opener's label: reasoning only when it says so (Harmony's
            # `analysis`, Muse's `self`); the answer's channel or a tool's
            # name opens no block, and its tokens count for nothing.
            self._label.append(token)
            if self._label_end.feed(token):
                self._end_head()
            elif self._message.feed(token):
                self._leave_head()
                self._begin_message()
            elif self._head_aborts():
                # ` to` followed by text, not by a recipient: no head.
                self._leave_head()
            else:
                self._close_on_end = self._header_overruns()
        elif self.limits.frame:
            self._at_frame(token)
        elif self._in_call:
            if self._call_end.feed(token):
                self._in_call = self._answered = False
        elif self._call_start.feed(token):
            self._in_call = True
        elif self._answered:
            pass
        elif self._start.feed(token):
            self._open()
        elif self._message.feed(token):
            self._begin_message()
        elif self._ahead is not None:
            self._ahead.append(token)
            if self._label_end.feed(token):
                self._pass_head()  # behind it stands the message's text
        elif self.limits.is_blank is not None and not self._start.matched:
            # An end marker that ends nothing is cut from the answer.
            is_text = token not in self.limits.end and not self.limits.is_blank(token)
            self._answered = is_text
        if finish_reason == "length" and self.in_reasoning:
            self.thinking_truncated = True

    def _begin_message(self) -> None:
        """Behind the marker that begins a message: its head comes next."""
        self._label_end = _Matcher(self.limits.label_end)
        self._start = _Matcher(self.limits.start)
        self._ahead = []
        self._window = bool(self.limits.frame)
        self._behind_close = False

    def _pass_head(self) -> None:
        """The head is read, or there is none: the message's text comes next."""
        self._label = []
        self._ahead = None
        self._window = self._behind_close = False
        self._head_paid = 0
        self._seeded_head = False

    def _at_frame(self, token: int) -> None:
        """A frame family outside a block: the frame opens the window, in
        which only the opener keeps it open; any other token is the
        answer's text and shuts it until the next frame."""
        if self._frame.feed(token):
            self._begin_message()
        elif self._window:
            if self._start.feed(token):
                self._open()
            elif not self._start.matched:
                self._window = self._behind_close = False

    def _open(self) -> None:
        """The opener is complete: a labelled family reads the head next,
        the others are inside the block from here."""
        if self.limits.label_end:
            self._state = "label"
            self._label = []
            return
        self._state = "reasoning"
        if not self._masks and self._no_room():
            # The opener came through unmasked into a block the budget
            # has no room for: closed at once, counted nothing.
            self._suppressed = self.last_suppressed = True
        self._count(self._opener_cost)
        self._gate_opener()
        self._maybe_arm()

    def _end_head(self) -> None:
        """The label's end: a head that means reasoning opens the block
        and is booked whole; the answer's or a tool's head opens nothing."""
        label = tuple(self._label[: -len(self.limits.label_end)])
        fired = self._close_on_end
        self._close_on_end = False
        if self._means_reasoning(label):
            self._state = "reasoning"
            cost = self._opener_cost + len(self._label) - self._head_paid
            unmasked = not self._masks or self._seeded_head
            if self._behind_close or (unmasked and self._overflows(cost)):
                # Only the head says whether it is reasoning (or the prompt
                # began it), and it does not fit what is left: closed at
                # once, counted nothing.
                self._suppressed = self.last_suppressed = True
            self._count(cost)
            if fired:
                # This step's logits forced the close's first token:
                # armed from here without a free token, the queue goes
                # on from its second.
                self._arm(free=0)
                self._pos = 1
                self._closed = mx.array(False)
            self._gate_opener()
            self._maybe_arm()
        else:
            self._state = "normal"
        self._pass_head()

    def _leave_block(self) -> None:
        """The tool opener ends the block, as the automaton routes it:
        nothing is forced inside a call, the opener's last token and the
        call count for nothing."""
        self._state = "normal"
        self._end = _Matcher(self.limits.end)
        if self._armed_at is not None:
            self._disarm()

    def _head_aborts(self) -> bool:
        verdict = self.limits.head_may_open
        return verdict is not None and not verdict(tuple(self._label))

    def _leave_head(self) -> None:
        self._state = "normal"
        self._label_end = _Matcher(self.limits.label_end)
        self._close_on_end = False
        self._pass_head()

    def _count(self, n: int) -> None:
        """`n` tokens of a block seen: the progress always, the published
        count only for a block the budget admitted."""
        self._seen += n
        if not self._suppressed:
            self.reasoning_tokens += n

    def _no_room(self) -> bool:
        """Another block - its entry (opener, label and label end), a free
        token and the counted part of the close - does not fit what is left."""
        limit = self.limits.max_tokens
        return limit is not None and limit - self.reasoning_tokens < self._min_block

    def _overflows(self, cost: int) -> bool:
        """A head of `cost` counted tokens and the close's counted part
        exceed what is left: a head that fits exactly is counted and
        closed at once (_close_on_end), a longer one is suppressed."""
        limit = self.limits.max_tokens
        return (
            limit is not None
            and self.reasoning_tokens + cost + self._close_counted > limit
        )

    def _header_overruns(self) -> bool:
        """The label so far, were it to end now, means reasoning and costs
        more than the gate planned for: no free token fits after it in
        what the budget has left (earlier blocks spent their share, all of
        it right behind a forced close)."""
        limit = self.limits.max_tokens
        if limit is None:
            return False
        so_far = tuple(self._label[: len(self._label) - self._label_end.matched])
        if not so_far or not self._means_reasoning(so_far):
            return False
        if self._behind_close:
            return True
        cost = self._opener_cost + len(so_far) + len(self.limits.label_end)
        cost -= self._head_paid
        return self.reasoning_tokens + cost > limit - 1 - self._close_counted

    def _means_reasoning(self, label: tuple[int, ...]) -> bool:
        verdict = self.limits.next_head.reasons if self._behind_close else None
        return _means_reasoning(self.limits, label, tuple(self._ahead or ()), verdict)

    @property
    def in_reasoning(self) -> bool:
        """Inside a block that counts; a suppressed block is no reasoning,
        so a length cut inside it is the answer's."""
        return self._state == "reasoning" and not self._suppressed

    def stable_for(self, tokens: int) -> bool:
        """The processor's state cannot change over the next `tokens`
        logits: no force in progress or closing, and `tokens` more counted
        tokens cannot arm one, up to an opener (`may_open`). A speculative
        cycle may then verify that many positions, calling the processor per
        position like a plain step would - the opener mask it may hold is a
        function of the context alone. Whether the tokens turn out counted or
        not does not matter: the bound assumes every one of them counts."""
        if self._pos < len(self._queue) or self._closing:
            return False
        if self._state == "label" or self._behind_close:
            return False  # the label decides whether counting starts
        limit = self.limits.max_tokens
        if limit is None or self._state != "reasoning":
            # Outside a block nothing counts until an opener comes through,
            # and the run ends there (`may_open`).
            return True
        # The force arms at `limit - 1 - close` (_maybe_arm) and the opener
        # mask at `limit - 2 - close` from the other side (_gate_opener):
        # the same bound, written once.
        return self.reasoning_tokens + tokens < limit - 1 - self._close_counted

    def may_open(self, token: int) -> bool:
        """Whether a block with a budget can begin at `token`, or right behind
        it: the processor has to see it before the token after the next, so a
        run of accepted drafts ends with it. Where a frame opens the message,
        the opener counts only behind it; elsewhere it is text."""
        limits = self.limits
        if limits.max_tokens is None or self._state == "reasoning" or self._block:
            return False
        if self._answered and not limits.call_end:
            return False  # else a call can end in the run, in front of `token`
        if token in limits.frame[-1:]:
            return True
        return (self._window or not limits.frame) and token in limits.start[-1:]

    def _is_forced(self, token: int) -> bool:
        """Once armed, the tokens after the free one are the queue's - unless
        the free token itself began the end marker, then the model's own
        close is merely completed and nothing counts as forced."""
        if self._armed_at is None:
            return False
        if self._state != "reasoning":
            return bool(self._closing) and not self._natural
        since = self._seen - self._armed_at
        if since < self._free:
            self._natural = token == self._guard
            return False
        return not self._natural

    def _follow_pre_phase(self, token: int) -> None:
        """Before the close: the token is the model's where its call let the
        model go on (one more free token). Then what the call in flight
        decided on it, as the device did, and how the next call decides."""
        mine, self._mine = self._mine, None
        ran, self._mode = self._mode, None
        if mine == _ANY or mine == token:
            self._free += 1
        need = 0
        table = self.limits.utf8
        if table is not None:
            need = self._missing = table.need(self._missing, token)
        if ran is None:
            return
        tool = self.limits.tool_start
        if ran == _DECIDE:
            if need:
                self._mine, self._mode = _ANY, _DECIDE
                return
            at = _advance(tool, self._tool.matched, token) if tool else 0
        elif token == tool[ran]:
            at = ran + 1
        else:
            # The close began a call before: the one in flight forced its second.
            self._pos = 2
            return
        if tool and at == len(tool):
            return  # the call: observe leaves the block with this token
        if self._step_ok(at):
            self._mine, self._mode = tool[at], at
        else:
            # The call in flight began the close: the next one goes on.
            self._pos = 1

    def _maybe_arm(self) -> None:
        limit = self.limits.max_tokens
        if limit is None or self._armed_at is not None:
            return
        # After arming, the free token follows, then the counted part of the
        # close: arm so that those still fit the budget.
        if self.reasoning_tokens >= limit - 1 - self._close_counted:
            self._arm(free=1)

    def _arm(self, free: int) -> None:
        after = self.limits.next_head
        self._leaves_head = after is not None and not self._behind_close
        self._queue = tuple(after.close if self._behind_close else self.limits.close)
        self._pos = 0
        self._closed = None
        self._natural = False
        self._armed_at = self._seen
        self._free = free
        # The model may be inside the marker already (its first tokens were
        # observed): then the free token continues it, not begins it.
        end = self.limits.end
        done = self._end.matched if free else 0
        self._guard = end[done] if done < len(end) else -1
        self._cont = tuple(end[done + 1 :])
        # The call after the free token may let the model go on: with a
        # character or a tool opener it began.
        tool = self.limits.tool_start
        self._shared = {self._queue[0], *self._cont[:1]}
        self._step_mask = mx.array([self._step_ok(i) for i in range(len(tool) + 1)])
        waits = bool(tool) or self.limits.utf8 is not None
        self._mode = _DECIDE if free and waits else None
        self._mine = None

    def _disarm(self) -> None:
        self._queue = ()
        self._pos = 0
        self._mode = self._mine = None
        self._armed_at = None
        self._closed = None
        self._closing = 0
        self._suppressed = False
        self._window = False

    def _gate_opener(self) -> None:
        """Mask the opener as soon as the allowance left cannot hold another
        block (_no_room). Checked on every counted token, because the mask
        reaches the logits two tokens later - by the time a block closes it
        must already be in place."""
        if not self._masks:
            # A masked opener keeps the model from the opener, not from the
            # channel: the block is let in and closed at once instead.
            return
        if self._no_room():
            self._block = True

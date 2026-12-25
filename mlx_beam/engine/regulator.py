"""The depth regulator: how many drafts a cycle verifies, chosen per cycle
from what was measured on this machine - the acceptance at each chain
position and the wall time of a cycle at each depth, against the wall time
of a plain step (depth 0, measured, not assumed).

Costs are per batch width: a step over B rows and a cycle over B rows are
measured for that B, and a width parks by itself. The acceptance per
position is one table for all widths (it is the proposer's, not the
batch's).

rate(B, k) = B * expected committed tokens per row at depth k / cost(B, k),
with E[committed] = 1 + p1 + p1 p2 + ... (the chain holds while every
earlier position held). The depth with the best rate runs, and the plain
step is one of them: it runs where its rate is PLAIN_MARGIN times that of
every draft. Meanwhile a few cycles go on now and then, so that the drafts
come back as soon as they win. After `PARK_AFTER` cycles in one losing
streak the width parks: no draft for a cooldown of steps that doubles each
time it parks again without a depth that won in between (from 128 to 512
steps). A park ends with no price from before it.
A depth never measured is priced from the plain step and the head's share
of it. The first cycle of a (width, depth) runs shapes no cycle ran before:
its time is held apart until the second replaces it.
A plain step sends its forward off, and what is left of it when the step
returns falls into the next one. So a step is a price only behind one of its
kind: a plain step after a cycle can be too cheap, and a cycle after a plain
step too dear.

The regulator picks the depth of one part, `applies_to` (the draft head);
rows another part drafted (a lookup, on its own depth, with a gate of its
own) feed neither the acceptance table nor the head's prices: a cycle with
such a row is booked apart, at the block that ran. In such a width
the head's price is the median of the last PRICE_SAMPLES cycles it ran
alone there, so one slow cycle is not the price, and a cycle is the head's
alone (`price_due`) while that price is missing or PRICE_EVERY steps of the
width old, the steps of a park included; such a cycle that books nothing
there counts as measured all the same.
With no part to regulate (cap None) it picks no depth and only measures.
"""

from __future__ import annotations

from collections import defaultdict, deque

# Acceptance and cost smoothing: 1/16 keeps ~16 cycles of memory.
EMA = 1 / 16
# What the plain step has to be faster by than every draft to run (oMLX and
# optiq switch at the same 3 %; placeholder).
PLAIN_MARGIN = 1.03
# Cycles in one losing streak before the regulator parks: 16 cycles of the
# smoothing let the acceptance recover from a dip first (MTPLX, oMLX).
PARK_AFTER = 16
# Cooldown in plain steps: first park, and the cap of the doubling. At 4096
# (MTPLX) drafts that hold again after 3000 bad tokens ran at 0.84 of the best
# speed, at 512 at 0.96; a head that never holds loses 0.007 (placeholder: from
# scripted times, 2026-12-24).
COOLDOWN_MIN = 128
COOLDOWN_MAX = 512
# Cost of one head call as a share of a plain step, for depths not yet
# measured: 0.056 on the 27B head (4.6 ms against an 82 ms step, 2026-09-19).
HEAD_SHARE = 0.056
# Acceptance assumed for a position never reached: what the 27B head held
# at positions 1..4 (0.87 / 0.79 / 0.74 / 0.66, 2026-09-19), then flat.
PRIOR_ACCEPTANCE = (0.87, 0.79, 0.74, 0.66)
# Cycles between probes of a neighbouring depth, so its cost stays current
# (placeholder).
PROBE_EVERY = 32
# Cycles in a row of such a probe while the plain step runs: the first is no
# price, and oMLX allows probes 15 % of the steps (placeholder).
PROBE_CYCLES = 4
# Cycles between one measured plain step, so the cost the cycles are held
# against is the plain step at the current context, not the warm-up's.
PLAIN_EVERY = 64
# Plain steps in a row to measure it: the first is behind no plain step.
PLAIN_STEPS = 2
# Steps of a width after which the head's own price beside a copy is due
# again (placeholder: the depth probe's cadence).
PRICE_EVERY = 32
# The head's own cycles whose median is its price beside a copy
# (placeholder: the fewest where one outlier is not the median).
PRICE_SAMPLES = 3
# Why a width runs plain steps, for /health.
MEASURED = "a plain step measures the price the cycles are held against"
FASTER = f"the plain step is faster than every draft; {PROBE_CYCLES} cycles go on every {PROBE_EVERY} steps"
PARKED = f"{PARK_AFTER} cycles in a losing streak: no draft for a cooldown of steps"


class Regulator:
    def __init__(self, cap: int | None, measure: bool = True):
        if cap is not None and cap < 1:
            raise ValueError("the draft cap must be at least 1")
        # None: no part takes a depth (a lookup alone), no table to keep.
        self.cap = cap
        # Whether observed wall times update the cost model; off, the costs
        # stay what a test set them to.
        self.measure = measure
        # A depth that runs every cycle, no regulation and no parking - for
        # tests that want a known shape of every cycle.
        self.fixed: int | None = None
        self.acceptance = self._priors()
        # How often each position was reached: what its smoothing rests on.
        self._seen = [0] * (cap or 0)
        # Per batch width: the plain step, the cycle at each depth, the park
        # state. A width appears at its first step.
        self.plain_cost: dict[int, float] = {}
        self.cycle_cost: dict[tuple[int, int], float] = {}
        # (width, depth) whose only sample is its first cycle; the second
        # replaces it (one cold sample: placeholder).
        self._cold: set[tuple[int, int]] = set()
        # Cycles with a row another part drafted, by the block that ran:
        # measured, never a price of the head's.
        self.copy_cost: dict[tuple[int, int], float] = {}
        self._copy_cold: set[tuple[int, int]] = set()
        # Per width: every step taken, a park's included - the clock the
        # ages below are read on.
        self._steps: dict[int, int] = defaultdict(int)
        # (width, depth) -> the head's last warm cycles there, alone, and the
        # step of the newest.
        self._samples: dict[tuple[int, int], deque] = {}
        self._sampled_at: dict[tuple[int, int], int] = {}
        # (width, depth) -> the step of the head's last cycle alone there
        # that booked no sample.
        self._missed_at: dict[tuple[int, int], int] = {}
        # Per width: the steps chosen while the plain step has no price.
        self._unpriced: dict[int, int] = defaultdict(int)
        # Per width: a price of the plain step fell due and did not come yet.
        self._is_due: dict[int, bool] = defaultdict(bool)
        # Per width: the rows the head drafted for in its last cycle alone.
        self._drafted: dict[int, int] = {}
        # The width of the plain step whose forward is still on its way; 0:
        # other work may be, the first step of a prompt among it.
        self._sent_off: int | None = None
        # Per width: the cycles left of a probe, and why depth 0 was chosen.
        self._probing: dict[int, int] = defaultdict(int)
        self._why: dict[int, str | None] = {}
        # Widths where rows copied beside the head's.
        self._mixed: dict[int, bool] = defaultdict(bool)
        self.depth: dict[int, int] = {}
        self.depth_last = cap or 0
        self.losses: dict[int, int] = defaultdict(int)
        self.parked: dict[int, bool] = defaultdict(bool)
        self.cooldown: dict[int, int] = defaultdict(int)
        self._next_cooldown: dict[int, int] = defaultdict(lambda: COOLDOWN_MIN)
        self.parks: dict[int, int] = defaultdict(int)
        self.tokens_saved = 0
        self._cycles: dict[int, int] = defaultdict(int)
        # The kind of the drafts this regulator judges; None: no part takes
        # a depth (a lookup alone).
        self.applies_to: str | None = None if cap is None else "mtp"
        # Per batch width: cycles in which a row was drafted by each kind.
        self.sources: dict[int, dict[str, int]] = defaultdict(lambda: defaultdict(int))

    # -- the model --------------------------------------------------------------

    def _priors(self) -> list[float]:
        return [
            PRIOR_ACCEPTANCE[min(i, len(PRIOR_ACCEPTANCE) - 1)]
            for i in range(self.cap or 0)
        ]

    def expected_committed(self, k: int) -> float:
        total, chain = 1.0, 1.0
        for i in range(k):
            chain *= self.acceptance[i]
            total += chain
        return total

    def cost(self, width: int, k: int) -> float | None:
        """Wall time of a cycle of `width` rows at depth k; None until a
        plain step of that width was measured. Unmeasured depths: the plain
        step plus one head call per row and draft."""
        plain = self.plain_cost.get(width)
        if k == 0:
            return plain
        measured = self._measured(width, k)
        if measured is not None or plain is None:
            return measured
        # HEAD_SHARE is a share of one row's step: too high from two rows
        # on, until the depth's second cycle replaces the guess.
        return plain * (1 + width * k * HEAD_SHARE)

    def _measured(self, width: int, k: int) -> float | None:
        """The head's own price of a cycle at depth k, None before it was
        measured: its smoothed time, or where rows copied beside the head the
        median of its last PRICE_SAMPLES cycles alone there."""
        key = (width, k)
        if self._mixed.get(width) and self.measure:
            samples = self._samples.get(key, ())
            if len(samples) < PRICE_SAMPLES:
                return None
            return sorted(samples)[len(samples) // 2]
        return None if key in self._cold else self.cycle_cost.get(key)

    def rate(self, width: int, k: int) -> float | None:
        c = self.cost(width, k)
        # A row the head may not draft for commits one token in a cycle too.
        rows = self._drafted.get(width, width)
        tokens = width + rows * (self.expected_committed(k) - 1)
        return None if not c else tokens / c

    def _best(self, width: int) -> int:
        """The depth, one draft at least, with the best expected rate."""
        return max(range(1, self.cap + 1), key=lambda k: self.rate(width, k))

    def _loses(self, width: int) -> bool:
        """Whether the plain step beats every draft. An estimate is no
        verdict: the best depth runs until it was measured."""
        best = self._best(width)
        if self._measured(width, best) is None:
            return False
        return self.rate(width, 0) >= PLAIN_MARGIN * self.rate(width, best)

    def _chosen(self, width: int, k: int, why: str | None = None) -> int:
        self.depth[width] = self.depth_last = k
        self._why[width] = why
        return k

    def _measures_plain(self, width: int, at: int) -> bool:
        """Whether step `at` since a price of the plain step fell due is a plain
        one: PLAIN_STEPS in a row, and the next where other work parted them."""
        if at == 0:
            self._is_due[width] = True
        is_next = self._is_due[width] and self._sent_off == width
        return 0 <= at < PLAIN_STEPS or (at == PLAIN_STEPS and is_next)

    def choose(self, width: int) -> tuple[int, bool]:
        """(depth, plain) for the next step of `width` rows. `plain`: a
        measured plain step is due - the first at a width, the price every
        cycle is held against, and one now and then so that price follows
        the context the cycles run in. Depth 0 without it: the plain step is
        the fastest choice, the width is parked, or nothing takes a depth; a
        part that drafts on its own depth may still be asked. Else the depth
        with the best expected rate, with a probe of a neighbour now and then
        so its cost does not go stale."""
        self._steps[width] += 1
        if self.fixed is not None:
            return self._chosen(width, self.fixed), self.fixed == 0
        if self.parked[width]:
            return self._chosen(width, 0, PARKED), False
        if width not in self.plain_cost:
            tries = self._unpriced[width] % PLAIN_EVERY
            self._unpriced[width] += 1
            if self._measures_plain(width, tries):
                return self._chosen(width, 0, MEASURED), True
            # Other work runs behind every step, so no two plain ones follow
            # each other and none is a price: the drafts run without it.
            depth = 0 if self.applies_to is None else self.cap
            return self._chosen(width, depth), False
        if self.applies_to is None:
            return self._chosen(width, 0), False
        self._cycles[width] += 1
        cycles = self._cycles[width]
        if self._probing[width]:
            self._probing[width] -= 1
            return self._chosen(width, self._best(width)), False
        if self._loses(width):
            if cycles % PROBE_EVERY == 0:
                self._probing[width] = PROBE_CYCLES - 1
                return self._chosen(width, self._best(width)), False
            # Where a lookup drafts at depth 0, the price comes from here.
            due = self._measures_plain(width, cycles % PROBE_EVERY - PROBE_EVERY // 2)
            return self._chosen(width, 0, FASTER), due
        if cycles >= PLAIN_STEPS and self._measures_plain(width, cycles % PLAIN_EVERY):
            return self._chosen(width, 0, MEASURED), True
        best = self._best(width)
        if cycles % PROBE_EVERY == 0:
            neighbours = [k for k in (best - 1, best + 1) if 1 <= k <= self.cap]
            if neighbours:
                # Every second probe is due at a plain step, so count by those: a
                # cycle behind one is no price.
                best = neighbours[(cycles // PLAIN_EVERY) % len(neighbours)]
        return self._chosen(width, best), False

    def price_due(self, width: int, k: int) -> bool:
        """Whether the next cycle of `width` rows at depth k is the head's
        alone, to measure its own price there: rows copied beside the head
        at this width, and that price is missing or its newest cycle
        PRICE_EVERY steps of the width old - a cycle alone there that
        booked nothing (`price_missed`) counts as one."""
        if not self.measure or self.fixed is not None or not self._mixed[width]:
            return False
        missed = self._missed_at.get((width, k))
        if missed is not None and self._steps[width] - missed < PRICE_EVERY:
            return False
        if self._measured(width, k) is None:
            return True
        return self._steps[width] - self._sampled_at[(width, k)] >= PRICE_EVERY

    def price_missed(self, width: int, k: int) -> None:
        """The head's cycle alone at depth k booked no sample there, it
        drafted nothing: the copies beside it do not wait on a price the head
        does not run."""
        self._missed_at[(width, k)] = self._steps[width]

    def tick(self, width: int) -> None:
        """A step of `width` rows went by: one step of a park's cooldown. A
        park ends without a price: none from before it is evidence for the
        context after it, and `choose` takes the plain step first."""
        if self.parked[width]:
            self.cooldown[width] -= 1
            if self.cooldown[width] <= 0:
                self.parked[width] = False
                self.losses[width] = 0
                self._why[width] = MEASURED  # what the next step is for
                if self.measure:
                    self.plain_cost.pop(width, None)
                    for table in (self.cycle_cost, self._samples):
                        for key in [key for key in table if key[0] == width]:
                            del table[key]

    def skipped(self, width: int) -> None:
        """The chosen cycle did not run (no row was eligible, or nobody
        drafted): the choice does not count as a cycle for the probe and
        plain cadence, and stays the depth chosen last."""
        if self._cycles[width] > 0:
            self._cycles[width] -= 1

    def unmeasured_plain(self, width: int) -> None:
        """A plain step of `width` rows ran that this regulator did not time."""
        self._sent_off = width

    def paused(self, is_idle: bool = True) -> None:
        """Other work came after the last step. `is_idle`: nothing is on its
        way any more; else the next step may wait for something, and is no
        price."""
        self._sent_off = None if is_idle else 0

    def reset(self) -> None:
        """Forget what the warm-up measured, at every width: its cycles ran
        cold (first shapes, kernels compiled on the way) over a prompt of a
        few tokens, and its acceptance is greedy rows' - none of it is this
        machine's steady state. The priors come back; the first real cycles
        measure."""
        self.acceptance = self._priors()
        self._seen = [0] * (self.cap or 0)
        self.plain_cost = {}
        self.cycle_cost = {}
        self._cold = set()
        self.copy_cost = {}
        self._copy_cold = set()
        self._samples = {}
        self._sampled_at = {}
        self._missed_at = {}
        self._unpriced.clear()
        self._drafted = {}
        self._sent_off = None
        self._why = {}
        self.depth = {}
        # Without a part to regulate no depth is chosen: 0, not the cap.
        self.depth_last = (self.cap or 0) if self.applies_to is not None else 0
        for per_width in (
            self.losses,
            self.parked,
            self.cooldown,
            self._next_cooldown,
            self.parks,
            self._cycles,
            self._steps,
            self.sources,
            self._mixed,
            self._probing,
            self._is_due,
        ):
            per_width.clear()
        self.tokens_saved = 0

    # -- observations -----------------------------------------------------------

    def observe_cycle(
        self,
        width: int,
        k: int,
        accepted: list[int],
        seconds: float,
        rejected: list[bool],
        sources: list[str | None] | None = None,
        lengths: list[int] | None = None,
        is_chosen: bool = False,
    ) -> None:
        """A cycle of `width` rows took `seconds`. `is_chosen`: k is the depth
        that was asked for; else it is the block that ran, where another part
        or one on its own depth drafted in it. Row i
        committed `accepted[i]` drafts, and `rejected[i]` says the
        position after them was compared and refused (false when the row's
        limit ended the cycle first, or the row had no draft there).
        `sources[i]` is the kind that drafted row i (None: no draft; all
        `applies_to` when not given), `lengths[i]` its drafts (k when not
        given)."""
        if sources is None:
            sources = [self.applies_to] * len(accepted)
        for kind in set(sources) - {None}:
            self.sources[width][kind] += 1
        shared = any(kind not in (None, self.applies_to) for kind in sources)
        drafted = lengths or [k] * len(sources)
        for n, m, refused, kind in zip(
            drafted, accepted, rejected, sources, strict=True
        ):
            if kind is None or kind != self.applies_to:
                continue
            # A block may be wider than the cap; the table ends at the cap.
            for i in range(min(k, self.cap)):
                # Never compared is no verdict; asked for and not drafted is one:
                # the position adds no token.
                if i >= m and not refused and not (is_chosen and i >= n):
                    break
                held = 1.0 if i < m else 0.0
                self.acceptance[i] += EMA * (held - self.acceptance[i])
                self._seen[i] += 1
                if i >= m:
                    break  # the chain ended here: deeper positions were not tried
        self.tokens_saved += sum(accepted)
        if shared and self.applies_to is not None and self.applies_to in sources:
            self._mixed[width] = True
        waited, self._sent_off = self._sent_off is not None, None
        cold = False
        key = (width, k)
        if self.measure and k > 0:
            if shared:
                self._book(self.copy_cost, self._copy_cold, key, seconds)
            elif not waited or key not in self.cycle_cost:
                cold = self._book(self.cycle_cost, self._cold, key, seconds)
                if not cold:
                    samples = self._samples.setdefault(key, deque(maxlen=PRICE_SAMPLES))
                    samples.append(seconds)
                    self._sampled_at[key] = self._steps[width]
        if cold or self.fixed is not None or width not in self.plain_cost:
            return
        # The head's rows are those it drafted: another part has its own gate.
        own = [
            (n, m)
            for n, m, kind in zip(drafted, accepted, sources, strict=True)
            if kind == self.applies_to
        ]
        if self.applies_to is None or not own:
            return
        if not shared:
            self._drafted[width] = len(own)
        depth = max(n for n, _ in own) if shared else k
        if self._loses(width):
            # A cycle that paid for itself ends the streak: the acceptance may lag
            # behind drafts that hold again. Rows of another part do not count.
            rows = sum(kind in (None, self.applies_to) for kind in sources)
            tokens = 1 + sum(m for _, m in own) / rows
            price = self.cost(width, min(depth, self.cap))
            is_loss = tokens * self.plain_cost[width] < price
            self.losses[width] = self.losses[width] + 1 if is_loss else 0
            if self.losses[width] >= PARK_AFTER:
                self._park(width)
            return
        self.losses[width] = 0
        # A part on its own depth can draft past the cap: no rate there.
        if depth <= self.cap and self._measured(width, depth) is not None:
            if self.rate(width, depth) > self.rate(width, 0):
                self._next_cooldown[width] = COOLDOWN_MIN

    @staticmethod
    def _book(table: dict, cold: set, key: tuple[int, int], seconds: float) -> bool:
        """Smooth one cycle's time into `table`; True for the key's first
        sample, which is held apart until the second replaces it."""
        old = table.get(key)
        if old is None:
            table[key] = seconds
            cold.add(key)
            return True
        if key in cold:
            table[key] = seconds
            cold.discard(key)
        else:
            table[key] = old + EMA * (seconds - old)
        return False

    def observe_plain(self, width: int, seconds: float) -> None:
        """A plain step of `width` rows took `seconds`, its price if one of the
        same width came right before it; while the width is parked it also
        counts the cooldown down."""
        waited, self._sent_off = self._sent_off == width, width
        if waited:
            self._is_due[width] = False
        if self.measure and waited:
            self._unpriced[width] = 0
            old = self.plain_cost.get(width)
            self.plain_cost[width] = (
                seconds if old is None else old + EMA * (seconds - old)
            )
        self.tick(width)

    def _park(self, width: int) -> None:
        self.parked[width] = True
        self.parks[width] += 1
        self.cooldown[width] = self._next_cooldown[width]
        self._next_cooldown[width] = min(self._next_cooldown[width] * 2, COOLDOWN_MAX)
        self.losses[width] = 0
        self._probing[width] = 0
        self._chosen(width, 0, PARKED)

    def describe(self) -> dict:
        """Costs, rates and the park state per batch width (the widths that
        took a step); the acceptance table is one for all."""
        # Copies first: /health reads from another thread than the worker.
        plain, cycle, copies, depth = (
            dict(self.plain_cost),
            dict(self.cycle_cost),
            dict(self.copy_cost),
            dict(self.depth),
        )
        parked, cooldown = dict(self.parked), dict(self.cooldown)
        parks, losses, why = dict(self.parks), dict(self.losses), dict(self._why)
        sources = {w: dict(c) for w, c in sorted(dict(self.sources).items())}
        widths = sorted(set(plain) | set(depth))
        regulated = self.applies_to is not None
        return {
            "cap": self.cap if regulated else None,
            "applies_to": self.applies_to,
            "depth_last": self.depth_last,
            "depth": {w: depth.get(w, self.cap or 0) for w in widths},
            # None without a part to regulate: no table, no rates.
            "acceptance_by_position": (
                [round(p, 3) for p in self.acceptance] if regulated else None
            ),
            "positions_seen": list(self._seen),
            "cost_ms": {
                "plain": {w: round(c * 1e3, 3) for w, c in sorted(plain.items())},
                # The head's own cycles, its prices; cycles with a copy apart.
                "cycle": _by_width(cycle),
                "copies": _by_width(copies),
            },
            "rate": (
                {
                    w: {
                        k: (None if r is None else round(r, 3))
                        for k in range(self.cap + 1)
                        for r in (self.rate(w, k),)
                    }
                    for w in widths
                }
                if regulated
                else None
            ),
            "sources": sources,
            "tokens_saved": self.tokens_saved,
            "parked": {w: parked.get(w, False) for w in widths},
            "cooldown_left": {
                w: cooldown.get(w, 0) if parked.get(w) else 0 for w in widths
            },
            "parks": {w: parks.get(w, 0) for w in widths},
            "losses": {w: losses.get(w, 0) for w in widths},
            "reason": {w: why.get(w) for w in widths},
        }


def _by_width(costs: dict) -> dict:
    """{(width, depth): seconds} as {width: {depth: ms}}."""
    return {
        w: {k: round(c * 1e3, 3) for (cw, k), c in sorted(costs.items()) if cw == w}
        for w in sorted({cw for cw, _ in costs})
    }

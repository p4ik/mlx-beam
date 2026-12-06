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
earlier position held). The depth with the best rate runs. A cycle that
commits fewer tokens than its depth's smoothed cost in plain steps of the
same width is a loss; after `PARK_AFTER` losses in a row the width parks
for a cooldown of steps that doubles each time it parks again without
a winning cycle in between (MTPLX's rule: 128 to 4096), then cycles again.
A depth never measured is priced from the plain step and the head's share
of it. The first cycle of a (width, depth) runs shapes no cycle ran before:
its time is held apart, the second replaces it, and it is not a loss.

The regulator picks the depth of one part, `applies_to` (the draft head);
rows another part drafted (a lookup, on its own depth, with a gate of its
own) feed neither the acceptance table nor the head's prices: a cycle with
such a row is booked apart, at the block that ran. In such a cycle the
head's rows - those it drafted and those nobody drafted - are judged on
their own, against the head's own price at its depth, and not at all
while there is none. That price is the median of the last PRICE_SAMPLES
cycles the head ran alone there, so one slow cycle is not the price.
Where rows copy beside the head, a cycle is the head's alone
(`price_due`) while that price is missing or PRICE_EVERY steps of the
width old, the steps of a park included; such a cycle that books nothing
there counts as measured all the same. A park ends with the price, and
the plain step if none was measured in it, measured anew: the next step
is plain, and its time is the plain price, not smoothed into the old one.
With no part to regulate (cap None) it picks no depth and only measures.
"""

from __future__ import annotations

from collections import defaultdict, deque

# Acceptance and cost smoothing: 1/16 keeps ~16 cycles of memory.
EMA = 1 / 16
# Losses in a row before the regulator parks (MTPLX, batch_policy.py).
PARK_AFTER = 16
# Cooldown in plain steps: first park, and the cap of the doubling.
COOLDOWN_MIN = 128
COOLDOWN_MAX = 4096
# Cost of one head call as a share of a plain step, for depths not yet
# measured: 0.056 on the 27B head (4.6 ms against an 82 ms step, 2026-09-19).
HEAD_SHARE = 0.056
# Acceptance assumed for a position never reached: what the 27B head held
# at positions 1..4 (0.87 / 0.79 / 0.74 / 0.66, 2026-09-19), then flat.
PRIOR_ACCEPTANCE = (0.87, 0.79, 0.74, 0.66)
# Cycles between probes of a neighbouring depth, so its cost stays current.
PROBE_EVERY = 32
# Cycles between one measured plain step, so the cost the cycles are held
# against is the plain step at the current context, not the warm-up's.
PLAIN_EVERY = 64
# Steps of a width after which the head's own price beside a copy is due
# again (placeholder: the depth probe's cadence).
PRICE_EVERY = 32
# The head's own cycles whose median is its price beside a copy
# (placeholder: the fewest where one outlier is not the median).
PRICE_SAMPLES = 3
PARKED = (
    f"{PARK_AFTER} cycles in a row committed fewer tokens than their cost in "
    "plain steps"
)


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
        # Positions reached so far, per position: an unreached position keeps
        # its prior, a reached one its EMA.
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
        # Per width: the step of the last measured plain step, and the step
        # a park began.
        self._plain_at: dict[int, int] = {}
        self._parked_at: dict[int, int] = {}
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
        key = (width, k)
        if key in self.cycle_cost and key not in self._cold:
            return self.cycle_cost[key]
        if plain is None:
            return None
        # HEAD_SHARE is a share of one row's step: too high from two rows
        # on, until the depth's second cycle replaces the guess.
        return plain * (1 + width * k * HEAD_SHARE)

    def _price(self, width: int, k: int) -> float | None:
        """The head's own price of a cycle at depth k: the median of its
        last PRICE_SAMPLES warm cycles alone there, None before; with
        `measure` off, the cost a test set."""
        if not self.measure:
            key = (width, k)
            return None if key in self._cold else self.cycle_cost.get(key)
        samples = self._samples.get((width, k))
        if not samples or len(samples) < PRICE_SAMPLES:
            return None
        return sorted(samples)[len(samples) // 2]

    def rate(self, width: int, k: int) -> float | None:
        c = self.cost(width, k)
        return None if not c else width * self.expected_committed(k) / c

    def _chosen(self, width: int, k: int) -> int:
        self.depth[width] = self.depth_last = k
        return k

    def choose(self, width: int) -> tuple[int, bool]:
        """(depth, plain) for the next step of `width` rows. `plain`: a
        measured plain step is due - the first at a width, the price every
        cycle is held against, and one now and then so that price follows
        the context the cycles run in. Depth 0 without it: the width is
        parked, or nothing takes a depth; a part that drafts on its own
        depth may still be asked. Else the depth with the best expected
        rate, with a probe of a neighbour now and then so its cost does not
        go stale."""
        self._steps[width] += 1
        if self.fixed is not None:
            return self._chosen(width, self.fixed), self.fixed == 0
        if self.parked[width]:
            return self._chosen(width, 0), False
        if width not in self.plain_cost:
            return self._chosen(width, 0), True
        if self.applies_to is None:
            return self._chosen(width, 0), False
        self._cycles[width] += 1
        cycles = self._cycles[width]
        if cycles % PLAIN_EVERY == 0:
            return self._chosen(width, 0), True
        rates = {k: self.rate(width, k) for k in range(1, self.cap + 1)}
        best = max(rates, key=lambda k: rates[k])
        if cycles % PROBE_EVERY == 0:
            neighbours = [k for k in (best - 1, best + 1) if 1 <= k <= self.cap]
            if neighbours:
                best = neighbours[(cycles // PROBE_EVERY) % len(neighbours)]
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
        if self._price(width, k) is None:
            return True
        return self._steps[width] - self._sampled_at[(width, k)] >= PRICE_EVERY

    def price_missed(self, width: int, k: int) -> None:
        """The head's cycle alone at depth k booked no sample there (it
        drafted nothing, or fewer): the copies beside it do not wait on a
        price the head does not run."""
        self._missed_at[(width, k)] = self._steps[width]

    def tick(self, width: int) -> None:
        """A step of `width` rows went by: one step of a park's cooldown.
        As the park ends, the head's prices from before it are dropped, and
        the plain step too when the park measured none: neither is evidence
        for the context after it, and `choose` takes the plain step first."""
        if self.parked[width]:
            self.cooldown[width] -= 1
            if self.cooldown[width] <= 0:
                self.parked[width] = False
                self.losses[width] = 0
                for key in [key for key in self._samples if key[0] == width]:
                    del self._samples[key]
                plain_at = self._plain_at.get(width, -1)
                if self.measure and plain_at < self._parked_at.get(width, 0):
                    self.plain_cost.pop(width, None)

    def skipped(self, width: int) -> None:
        """The chosen cycle did not run (no row was eligible, or nobody
        drafted): the choice does not count as a cycle for the probe and
        plain cadence, and stays the depth chosen last."""
        if self._cycles[width] > 0:
            self._cycles[width] -= 1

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
        self._plain_at = {}
        self._parked_at = {}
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
    ) -> None:
        """A cycle of `width` rows over a block of k drafts took `seconds`;
        row i committed `accepted[i]` drafts, and `rejected[i]` says the
        position after them was compared and refused (false when the row's
        limit ended the cycle first, or the row had no draft there).
        `sources[i]` is the kind that drafted row i (None: no draft; all
        `applies_to` when not given), `lengths[i]` its drafts (k when not
        given)."""
        if sources is None:
            sources = [self.applies_to] * len(accepted)
        for kind in set(sources) - {None}:
            self.sources[width][kind] += 1
        for m, refused, kind in zip(accepted, rejected, sources, strict=True):
            if kind is None or kind != self.applies_to:
                continue
            # A block may be wider than the cap; the table ends at the cap.
            for i in range(min(k, self.cap)):
                if i >= m and not refused:
                    break  # never compared: no verdict for this position
                held = 1.0 if i < m else 0.0
                if self._seen[i] == 0:
                    self.acceptance[i] = held
                else:
                    self.acceptance[i] += EMA * (held - self.acceptance[i])
                self._seen[i] += 1
                if i >= m:
                    break  # the chain ended here: deeper positions were not tried
        self.tokens_saved += sum(accepted)
        shared = any(kind not in (None, self.applies_to) for kind in sources)
        if shared and self.applies_to is not None and self.applies_to in sources:
            self._mixed[width] = True
        cold = False
        if self.measure and k > 0:
            if shared:
                self._book(self.copy_cost, self._copy_cold, (width, k), seconds)
            else:
                cold = self._book(self.cycle_cost, self._cold, (width, k), seconds)
                if not cold:
                    samples = self._samples.setdefault(
                        (width, k), deque(maxlen=PRICE_SAMPLES)
                    )
                    samples.append(seconds)
                    self._sampled_at[(width, k)] = self._steps[width]
        plain = self.plain_cost.get(width)
        if plain is None or cold or self.fixed is not None or self.applies_to is None:
            return
        # The head's rows: those it drafted and those nobody drafted; another
        # part's rows are its gate's to judge.
        mine = [i for i, kind in enumerate(sources) if kind in (None, self.applies_to)]
        if not any(sources[i] == self.applies_to for i in mine):
            return
        drafted = lengths or [k] * len(sources)
        # Where rows copy beside the head, only its own price at its depth:
        # the block that ran is not the head's, an estimate is no verdict,
        # and its rare cycles alone would leave a smoothed cost stale.
        cost = (
            self._price(width, max(drafted[i] for i in mine))
            if self._mixed[width]
            else self.cost(width, k)
        )
        if not cost:
            return
        # Against the depth's smoothed cost, not this one sample: a loss is
        # a cycle whose rows committed fewer tokens than their price in
        # plain steps of the same width, each of which commits one per row.
        if sum(1 + accepted[i] for i in mine) / cost < len(mine) / plain:
            self.losses[width] += 1
            if self.losses[width] >= PARK_AFTER:
                self._park(width)
        else:
            self.losses[width] = 0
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
        """A plain step of `width` rows took `seconds`; while the width is
        parked it also counts the cooldown down."""
        if self.measure:
            old = self.plain_cost.get(width)
            self.plain_cost[width] = (
                seconds if old is None else old + EMA * (seconds - old)
            )
            self._plain_at[width] = self._steps[width]
        self.tick(width)

    def _park(self, width: int) -> None:
        self.parked[width] = True
        self._parked_at[width] = self._steps[width]
        self.parks[width] += 1
        self.cooldown[width] = self._next_cooldown[width]
        self._next_cooldown[width] = min(self._next_cooldown[width] * 2, COOLDOWN_MAX)
        self.losses[width] = 0
        self._chosen(width, 0)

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
        parks, losses = dict(self.parks), dict(self.losses)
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
            "reason": {w: PARKED if parked.get(w) else None for w in widths},
        }


def _by_width(costs: dict) -> dict:
    """{(width, depth): seconds} as {width: {depth: ms}}."""
    return {
        w: {k: round(c * 1e3, 3) for (cw, k), c in sorted(costs.items()) if cw == w}
        for w in sorted({cw for cw, _ in costs})
    }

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
own) feed the cost of the block that ran but not the acceptance table. In a
cycle with such rows the head's rows - those it drafted and those nobody
drafted - are judged on their own, at the cost of a cycle at the head's
depth: a lookup's wide block is not the head's loss. With no part to
regulate (cap None) it picks no depth and only measures.
"""

from __future__ import annotations

from collections import defaultdict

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
        alone, to measure its own price there."""
        return False

    def tick(self, width: int) -> None:
        """A step of `width` rows went by: one step of a park's cooldown."""
        if self.parked[width]:
            self.cooldown[width] -= 1
            if self.cooldown[width] <= 0:
                self.parked[width] = False
                self.losses[width] = 0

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
            self.sources,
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
        key = (width, k)
        cold = False
        if self.measure and k > 0:
            old = self.cycle_cost.get(key)
            if old is None:
                self.cycle_cost[key] = seconds
                self._cold.add(key)
                cold = True
            elif key in self._cold:
                self.cycle_cost[key] = seconds
                self._cold.discard(key)
            else:
                self.cycle_cost[key] = old + EMA * (seconds - old)
        plain = self.plain_cost.get(width)
        if plain is None or cold or self.fixed is not None or self.applies_to is None:
            return
        # The head's rows: those it drafted and those nobody drafted; another
        # part's rows are its gate's to judge.
        mine = [i for i, kind in enumerate(sources) if kind in (None, self.applies_to)]
        if not any(sources[i] == self.applies_to for i in mine):
            return
        drafted = lengths or [k] * len(sources)
        # Priced at the head's own depth: a copy that makes the block wider
        # is no loss of the head's, which drafts the same either way.
        cost = self.cost(width, max(drafted[i] for i in mine))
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

    def observe_plain(self, width: int, seconds: float) -> None:
        """A plain step of `width` rows took `seconds`; while the width is
        parked it also counts the cooldown down."""
        if self.measure:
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
        self._chosen(width, 0)

    def describe(self) -> dict:
        """Costs, rates and the park state per batch width (the widths that
        took a step); the acceptance table is one for all."""
        # Copies first: /health reads from another thread than the worker.
        plain, cycle, depth = (
            dict(self.plain_cost),
            dict(self.cycle_cost),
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
                "cycle": {
                    w: {
                        k: round(c * 1e3, 3)
                        for (cw, k), c in sorted(cycle.items())
                        if cw == w
                    }
                    for w in sorted({cw for cw, _ in cycle})
                },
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

"""The pace of the prefill: how many tokens the next call may read so that it
ends in time. A call cannot be interrupted, and an answer that is written beside it
waits until it ends, as does a request that comes in the middle of it.

The first call is small. The time each call takes gives the price of a token, and
the next call is as large as its time allows. The price stays known while the
model runs. The pace proposes a width, and the prefill valve cuts it to what fits
into memory. The caller says how long a call took: there is no clock here.
"""

from __future__ import annotations

import logging
from math import sqrt
from sys import maxsize

from mlx_beam.engine.valve import GRID

logger = logging.getLogger(__name__)

# How long a call may take while no answer is written beside it: what a request that
# comes in the middle of it waits (placeholder).
ALONE_S = 1.0
# And while one is: 0.5 s of pause for the answer, less the step that ends
# the pause and the part of a call that a narrower one does not save (placeholder).
BESIDE_S = 0.45
# The first call of a model, and for each row the smallest beside an answer. Over all
# rows it is too small: two prompts of 30,000 tokens, GLM-4.7-Flash, were read in 151 s
# with pauses up to 1.2 s, and with 256 for each in 102 s and 1.5 (2026-12-25, M5 Ultra).
SMALLEST = 256
# The smallest call with nobody beside it, for each row: that of a set slice. A
# narrower one shortens no pause and reads slower: GLM-4.7-Flash took 358 s for 100,000
# tokens down to 256 a call, and 306 s with 512 (2026-12-25, M5 Ultra).
LEAST_ALONE = 512
# A call of so many tokens says what a token costs, also one that a limit keeps
# narrow (placeholder: half the smallest call, which rows on the grid can come to).
LEAST_SAMPLE = SMALLEST // 2
# And one that is dearer than known counts once it took this long (placeholder: half
# of what it may beside others; a shorter one keeps its time whatever a token costs).
LONG_S = BESIDE_S / 2
# A price from a shorter context counts as if all of it grew with the context, but for
# so many tokens (placeholder). From 500 to 35,000 tokens GLM-4.7-Flash gets 9 times as
# dear, and this says 5; from 350 to 96,000 a 27B hybrid gets 1.9 times as dear, and
# this says 12 (2026-12-24 and 25, M5 Ultra). To say too much costs one small call.
FLAT_CONTEXT = 8192
# Why a call has its size, for /health.
UNMEASURED = "no call has been measured yet"
BY_TIME = "the time a call may take"
AT_LEAST = "no call is planned smaller"


class PrefillPace:
    def __init__(self, most: int | None = None):
        # The limit that is set for the tokens of a row in a call, None without one: the
        # scheduler keeps it, and calls below it are no exception.
        self.most = most
        self.seconds_per_token: float | None = None
        # Where the call that gave the price ended.
        self.context = 0
        self.samples = 0
        # Of the width that was asked for last.
        self.reason = UNMEASURED

    def _price(self, context: int) -> float:
        """Seconds a token takes behind `context` tokens, too many rather than too
        few: the next call of the same prompt has the price as it was measured."""
        growth = (context + FLAT_CONTEXT) / (self.context + FLAT_CONTEXT)
        return self.seconds_per_token * max(1.0, growth)

    def _least(self, rows: int, is_alone: bool) -> int:
        """The tokens a call reads however long it takes, once a call was measured."""
        return rows * (LEAST_ALONE if is_alone else SMALLEST)

    def tokens(self, rows: int, context: int, is_alone: bool) -> int:
        """The tokens of the next call, over all its rows."""
        if self.seconds_per_token is None:
            return SMALLEST
        flat = (ALONE_S if is_alone else BESIDE_S) / self._price(context)
        # The call makes the context longer itself: n tokens take n * (1 + n / room)
        # times the price. Without that one of GLM-4.7-Flash took 1.7 s, not 1.
        room = context + FLAT_CONTEXT
        in_time = int(room / 2 * (sqrt(1 + 4 * flat / room) - 1))
        least = self._least(rows, is_alone)
        self.reason = BY_TIME if in_time > least else AT_LEAST
        return max(least, in_time)

    def width(self, rows: int, context: int, is_alone: bool) -> int:
        """The tokens of the next call for each of its `rows` rows, on the grid of
        the valve. `context`: the tokens before it, of the longest row."""
        tokens = self.tokens(rows, context, is_alone)
        return max(GRID, tokens // rows // GRID * GRID)

    def observe(self, tokens: int, context: int, seconds: float) -> None:
        """A call of `tokens` over all rows took `seconds` and ended at `context`.
        The rest of a prompt has a high price for each token, and that says nothing
        about a large call: a price above the known one counts from a call that took
        a good part of the time it may, whatever kept it narrow. The first price comes
        from any call on the grid, and where all are narrower, from those."""
        is_known = self.seconds_per_token is not None
        least = LEAST_SAMPLE if is_known else GRID
        if tokens < min(least, self.most or least) or seconds <= 0:
            return
        price = seconds / tokens
        if is_known and seconds < LONG_S and price >= self._price(context):
            return
        self.seconds_per_token, self.context = price, context
        self.samples += 1
        if self.samples == 2:  # the first can be a cold one
            alone, beside = (
                min(self.width(1, context, is_alone), self.most or maxsize)
                for is_alone in (True, False)
            )
            logger.info(
                "prefill: %d tokens per second; the next call of one prompt reads %d "
                "tokens alone, and %d beside an answer",
                *(1 / price, alone, beside),
            )

    def describe(self) -> dict:
        price = self.seconds_per_token
        return {
            "tokens_per_second": None if price is None else round(1 / price),
            # The tokens before the next call of that prompt; a longer one starts
            # with fewer.
            "context": self.context,
            "samples": self.samples,
            # What a call may take.
            "seconds": {"alone": ALONE_S, "beside": BESIDE_S},
        }

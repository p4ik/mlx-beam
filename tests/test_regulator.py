"""The depth regulator: rates from measured acceptance and cost per batch
width, the plain step as one of the choices, parking on a losing streak with
a doubling cooldown, and the engine following it."""

import random

import pytest

from mlx_beam.api.metrics import render
from mlx_beam.engine import GenerationRequest
from mlx_beam.engine.regulator import (
    COOLDOWN_MAX,
    COOLDOWN_MIN,
    EMA,
    FASTER,
    HEAD_SHARE,
    MEASURED,
    PARK_AFTER,
    PARKED,
    PLAIN_EVERY,
    PLAIN_MARGIN,
    PLAIN_STEPS,
    PRICE_EVERY,
    PRICE_SAMPLES,
    PROBE_CYCLES,
    PROBE_EVERY,
    Regulator,
)
from tests.test_speculative import (
    OracleProposer,
    collect,
    plain_rows,
    plain_transcript,
    run_speculative,
    submit_together,
    tiny_qwen35,
    tokens_of,
)


def loaded(cap=3, plain=1.0, acceptance=(0.9, 0.8, 0.7), costs=None, width=1):
    """A regulator with a frozen cost model at one batch width."""
    reg = Regulator(cap, measure=False)
    reg.plain_cost = {width: plain}
    reg.acceptance = list(acceptance)
    reg.cycle_cost = {(width, k): c for k, c in (costs or {}).items()}
    return reg


def price_plain(reg, width, seconds):
    """Two plain steps in a row: the second is the price."""
    for _ in range(PLAIN_STEPS):
        reg.observe_plain(width, seconds)


# A head whose drafts never held.
USELESS = (0.0, 0.0, 0.0)


def lose(reg, width, k, cost, times=1):
    """Cycles in which no row's draft held."""
    for _ in range(times):
        reg.observe_cycle(width, k, [0] * width, cost, [True] * width)


def drive(reg, steps, plain, cycle, holds):
    """`steps` steps of one row as the engine runs them, with fixed times:
    `cycle(k)` is that of a cycle at depth k, `holds(n)` the drafts the n-th
    cycle keeps. The depth of each step."""
    depths, cycles = [], 0
    for _ in range(steps):
        k, _due = reg.choose(1)
        if k == 0:
            reg.observe_plain(1, plain)
        else:
            m = min(k, holds(cycles))
            reg.observe_cycle(1, k, [m], cycle(k), [m < k])
            cycles += 1
        depths.append(k)
    return depths


def test_the_plain_step_runs_where_it_is_faster_and_the_drafts_come_back():
    """Every second draft holds: 1.5 tokens in 1.65 plain steps, so the plain
    step is 10 % faster. When the drafts hold again they run again, from the
    probes that went on in between."""
    reg = Regulator(1)
    cost = {"plain": 0.0100, "cycle": lambda k: 0.0165}
    drive(reg, 200, **cost, holds=lambda n: n % 2)
    depths = drive(reg, 2 * PROBE_EVERY, **cost, holds=lambda n: n % 2)
    assert depths.count(0) >= 2 * (PROBE_EVERY - PROBE_CYCLES)
    reg = Regulator(1)
    drive(reg, 60, **cost, holds=lambda n: n % 2)
    assert not reg.parked[1]
    drive(reg, 6 * PROBE_EVERY, **cost, holds=lambda n: 1)
    depths = drive(reg, PROBE_EVERY, **cost, holds=lambda n: 1)
    assert depths.count(1) >= PROBE_EVERY - PLAIN_STEPS


def test_the_plain_step_needs_a_margin():
    """Two percent faster is noise, four percent is the plain step's."""
    for faster, depth in ((1.02, 1), (1.04, 0)):
        reg = loaded(cap=1, acceptance=(0.5,), costs={1: 1.5 * faster})
        assert reg.choose(1) == (depth, False), faster


def test_a_depth_never_measured_runs_before_the_plain_step_wins():
    """The estimate has the drafts lose; only their measured price decides."""
    reg = loaded(cap=1, acceptance=(0.0,))
    assert reg.rate(1, 0) > PLAIN_MARGIN * reg.rate(1, 1)
    assert reg.choose(1) == (1, False)
    reg.cycle_cost[(1, 1)] = reg.cost(1, 1)
    assert reg.choose(1) == (0, False)


def test_measuring_every_depth_after_a_park_does_not_reset_the_cooldown():
    """Behind a park the depths not measured yet look cheap. A dear one that
    was measured is no win, and the next park is twice as long."""
    reg = Regulator(3)
    cooldowns = []
    for _ in range(4000):
        parks = reg.parks[1]
        drive(reg, 1, 0.010, lambda k: 0.020, lambda n: n % 2)
        if reg.parks[1] > parks:
            cooldowns.append(reg.cooldown[1])
    assert cooldowns[:3] == [COOLDOWN_MIN, 2 * COOLDOWN_MIN, 4 * COOLDOWN_MIN]


def test_a_dip_of_eight_cycles_starts_no_park():
    """The drafts hold, then eight cycles in a row that are counted as losses:
    they go on or come back, and no pause without drafts begins."""
    reg = Regulator(1)
    cost = {"plain": 0.0100, "cycle": lambda k: 0.0180}
    drive(reg, 100, **cost, holds=lambda n: 1)
    dip = []
    while reg.losses[1] < 8 and len(dip) < 300:
        dip += drive(reg, 1, **cost, holds=lambda n: 0)
    assert reg.losses[1] == 8 and 0 in dip
    drive(reg, 200, **cost, holds=lambda n: 1)
    depths = drive(reg, PROBE_EVERY, **cost, holds=lambda n: 1)
    assert reg.parks[1] == 0 and depths.count(1) >= PROBE_EVERY - PLAIN_STEPS


def test_drafts_that_hold_again_start_no_park():
    """A dear cycle needs a high acceptance, which lags behind drafts that hold
    again: their cycles pay for themselves and are no loss."""
    reg = Regulator(1)
    cost = {"plain": 0.0100, "cycle": lambda k: 0.0180}
    drive(reg, 1000, **cost, holds=lambda n: 0)
    while reg.parked[1]:
        drive(reg, 1, **cost, holds=lambda n: 0)
    parks = reg.parks[1]
    drive(reg, 12 * PROBE_EVERY, **cost, holds=lambda n: 1)
    depths = drive(reg, PROBE_EVERY, **cost, holds=lambda n: 1)
    assert reg.parks[1] == parks and depths.count(1) >= PROBE_EVERY - PLAIN_STEPS


def test_a_row_that_copies_is_no_row_whose_drafts_failed():
    """Beside it every draft of the head holds, two tokens in 1.8 plain steps,
    while the acceptance still lags: no cycle is a loss."""
    reg = loaded(cap=1, acceptance=(0.0,), costs={1: 1.8}, width=2)
    lose(reg, 2, 1, 1.8, PARK_AFTER - 1)
    assert reg.losses[2] == PARK_AFTER - 1
    for _ in range(PARK_AFTER):
        assert reg._loses(2)
        reg.observe_cycle(
            2, 16, [16, 1], 2.0, [False, False], ["lookup", "mtp"], [16, 1]
        )
    assert reg.losses[2] == 0 and not reg.parked[2]


def test_two_dips_with_a_good_stretch_between_start_no_park():
    """The losses of the first are over when the drafts win again."""
    reg = Regulator(1)
    cost = {"plain": 0.0100, "cycle": lambda k: 0.0130}
    drive(reg, 100, **cost, holds=lambda n: 1)
    for _ in range(2):
        for _ in range(500):
            if reg.losses[1] < PARK_AFTER - 4:
                drive(reg, 1, **cost, holds=lambda n: 0)
        assert reg.losses[1] == PARK_AFTER - 4
        drive(reg, 200, **cost, holds=lambda n: 1)
        assert reg.losses[1] == 0
    assert reg.parks[1] == 0


def test_a_row_that_gets_no_drafts_counts_one_token_in_a_cycle():
    """One of four rows drafts, and four of five of its drafts hold: 4.8 tokens
    in 1.4 plain steps, which write 5.6. The plain step runs, and the head
    parks; with every row drafting at that price it goes on."""
    for rows, wins in ((1, False), (4, True)):
        reg = Regulator(1)
        kinds = ["mtp"] * rows + [None] * (4 - rows)
        depths = []
        for n in range(1000):
            k, _due = reg.choose(4)
            depths.append(k)
            if k == 0:
                reg.observe_plain(4, 0.010)
                continue
            holds = n % 5 > 0
            accepted = [holds if kind else 0 for kind in kinds]
            refused = [not holds and kind is not None for kind in kinds]
            lengths = [1 if kind else 0 for kind in kinds]
            reg.observe_cycle(4, 1, accepted, 0.014, refused, kinds, lengths)
        assert (reg.parks[4] == 0) == wins
        assert (depths.count(1) > 900) == wins and (depths.count(0) > 900) != wins


def test_a_step_is_a_price_only_behind_one_of_its_kind():
    """A plain step sends its forward off and waits for the one before it: the
    first one waits for nothing, and a cycle behind one waits for both. Work of
    another kind in between lets that forward come to its end."""
    reg = Regulator(1)
    reg.observe_plain(1, 0.001)
    assert reg.choose(1) == (0, True)  # no price yet
    reg.observe_plain(1, 0.010)
    assert reg.cost(1, 0) == 0.010
    for seconds in (0.030, 0.012):
        reg.observe_cycle(1, 1, [1], seconds, [False])
    assert reg.cost(1, 1) == 0.012
    for _ in range(PARK_AFTER):
        reg.observe_plain(1, 0.001)
        reg.observe_cycle(1, 1, [1], 0.030, [False])
    assert (reg.cost(1, 0), reg.cost(1, 1)) == (0.010, 0.012)
    # A plain step nobody timed, and one of another width, count as one too.
    reg.unmeasured_plain(1)
    reg.observe_cycle(1, 1, [1], 0.030, [False])
    reg.unmeasured_plain(2)
    reg.observe_plain(1, 0.001)
    assert (reg.cost(1, 0), reg.cost(1, 1)) == (0.010, 0.012)
    # Behind a prefill nothing is on its way: the plain step is no price, the
    # cycle is one.
    reg.paused()
    reg.observe_plain(1, 0.001)
    reg.paused()
    reg.observe_cycle(1, 1, [1], 0.028, [False])
    assert reg.cost(1, 0) == 0.010
    assert reg.cost(1, 1) == pytest.approx(0.012 + EMA * 0.016)


def test_a_step_that_may_wait_for_other_work_is_no_price():
    """The first step of a prompt can hold more than a step, such as the
    quantization of its cache: neither the plain step nor the cycle behind it
    is a price."""
    reg = Regulator(1)
    reg.paused(is_idle=False)
    reg.observe_plain(1, 0.050)
    assert reg.cost(1, 0) is None
    reg.observe_plain(1, 0.010)
    assert reg.cost(1, 0) == 0.010
    for seconds in (0.030, 0.012):
        reg.paused()
        reg.observe_cycle(1, 1, [1], seconds, [False])
    reg.paused(is_idle=False)
    reg.observe_cycle(1, 1, [1], 0.040, [False])
    assert reg.cost(1, 1) == 0.012


def test_drafts_run_where_no_plain_step_can_be_priced():
    """Other work runs behind every step, a prompt that waits for memory: two
    plain steps never follow each other. The drafts run without a price, and
    the plain step is tried again now and then."""
    reg = Regulator(3)
    chosen = []

    def step():
        k, plain = reg.choose(1)
        chosen.append(k)
        if k == 0:
            reg.observe_plain(1, 0.001)
        else:
            reg.observe_cycle(1, k, [k], 0.012, [False])

    for _ in range(3 * PLAIN_EVERY):
        step()
        reg.paused()
    assert reg.cost(1, 0) is None
    assert chosen == ([0] * PLAIN_STEPS + [3] * (PLAIN_EVERY - PLAIN_STEPS)) * 3
    # The other work is over: the next two plain steps give the price.
    for _ in range(PLAIN_STEPS):
        step()
    assert reg.cost(1, 0) == 0.001 and reg.choose(1)[0] > 0
    # Without it again, as behind a pause, the plain step comes first.
    del reg.plain_cost[1]
    reg.paused()
    assert [reg.choose(1)[0] for _ in range(PLAIN_STEPS + 1)] == [0] * PLAIN_STEPS + [3]


def test_the_price_of_a_plain_step_that_wins_takes_two_in_a_row():
    """A lookup drafts at depth 0 and leaves no plain step but those that are
    due: one alone would be behind a cycle, and no price."""
    reg = loaded(costs={1: 9.0, 2: 9.0, 3: 9.0})
    steps = [reg.choose(1) for _ in range(4 * PROBE_EVERY)]
    due = [i for i, (k, plain) in enumerate(steps) if plain]
    assert len(due) == 4 * PLAIN_STEPS and all(steps[i][0] == 0 for i in due)
    assert all(due[i + 1] == due[i] + 1 for i in range(0, len(due), PLAIN_STEPS))


def test_a_lookup_alone_runs_where_no_plain_step_can_be_priced():
    """It is asked at depth 0, except in the plain steps that try for a price."""
    reg = Regulator(None)
    asked = []
    for _ in range(2 * PLAIN_EVERY):
        k, plain = reg.choose(1)
        assert k == 0
        asked.append(not plain)
        if plain:
            reg.observe_plain(1, 0.001)
        reg.paused()
    assert asked == ([False] * PLAIN_STEPS + [True] * (PLAIN_EVERY - PLAIN_STEPS)) * 2
    tries = [reg.choose(1) for _ in range(PLAIN_STEPS + 1)]
    assert tries == [(0, True)] * PLAIN_STEPS + [(0, False)]
    reg.reset()
    assert reg.choose(1) == (0, True)


def test_health_says_why_a_width_runs_plain_steps():
    reg = Regulator(1)
    reasons = []
    for _ in range(3 * PARK_AFTER * PROBE_EVERY // PROBE_CYCLES):
        drive(reg, 1, 0.010, lambda k: 0.030, lambda n: 0)
        described = reg.describe()
        reason = described["reason"][1]
        assert (reason is None) == (described["depth"][1] > 0)
        if reason and reason not in reasons:
            reasons.append(reason)
    measured, faster, parked = reasons
    assert "measures" in measured and "faster than every draft" in faster
    assert "losing streak" in parked


def test_a_park_that_ended_is_no_reason_in_health():
    """Also where the width takes no step after the last of the park."""
    reg = loaded(cap=1, acceptance=(0.0,), costs={1: 1.8})
    lose(reg, 1, 1, 1.8, PARK_AFTER)
    assert reg.parked[1] and reg.describe()["reason"][1] == PARKED
    while reg.parked[1]:
        assert reg.choose(1) == (0, False)
        reg.observe_plain(1, 1.0)
    assert reg.describe()["reason"][1] == MEASURED


def test_health_names_why_a_width_runs_plain_steps_at_the_top():
    """Not a step that only measures its price: that stands with the width."""
    model = tiny_qwen35()
    with run_speculative(model, OracleProposer(lambda call: 0)) as engine:
        reg = engine.speculator.regulator
        for why, top in ((MEASURED, None), (FASTER, f"batch width 1: {FASTER}")):
            engine.speculator.count_plain(1)
            reg._chosen(1, 0, why)
            h = engine.health()["speculative"]
            assert h["by_width"][1]["reason"] == why and h["reason"] == top
            assert not h["parked"] and h["depth"] == 0


def test_one_interruption_does_not_cost_the_plain_step_its_price():
    """The second try follows on a prefill call and is none; the next step is."""
    reg = Regulator(3)
    for _ in range(PLAIN_STEPS):
        assert reg.choose(1) == (0, True)
        reg.paused()
        reg.observe_plain(1, 0.010)
    assert 1 not in reg.plain_cost and reg.choose(1) == (0, True)
    reg.observe_plain(1, 0.010)
    assert reg.plain_cost[1] == 0.010


@pytest.mark.parametrize("every", [None, 2, 3, 4])
@pytest.mark.parametrize("wins", ["the drafts", "the plain step"])
def test_the_plain_price_stays_current_where_other_work_runs_now_and_then(wins, every):
    """A prompt that waits for memory is tried again behind every second step,
    where steps are slow. It parts the two that measure, every time: the next one
    is the price then, and only then. Where the plain step wins, a lookup drafts at
    depth 0 and leaves none but these."""
    if wins == "the drafts":
        period, holds, cycle_s = PLAIN_EVERY, 3, 0.012
    else:
        period, holds, cycle_s = PROBE_EVERY, 0, 0.030
    for first in range(every or 1):
        reg, priced, taken = Regulator(3), [], []
        for i in range(period, 5 * period):
            if every and i % every == first:
                reg.paused(is_idle=False)
            k, plain = reg.choose(1)
            before = reg.plain_cost.get(1)
            if plain:
                taken.append(i)
                reg.observe_plain(1, 0.010 + i * 1e-6)
            elif k:
                reg.observe_cycle(1, k, [min(holds, k)], cycle_s, [holds < k])
            else:
                reg.observe_cycle(1, 4, [2], 0.012, [True], ["ngram"])
            if reg.plain_cost.get(1) != before:
                priced.append(i)
        assert not reg.parked[1] and len(priced) >= 4
        gaps = [b - a for a, b in zip(priced, priced[1:], strict=False)]
        assert max(gaps) <= period + PLAIN_STEPS, (first, priced)
        # A third one where the second is a price would be a draft less.
        assert len(taken) <= PLAIN_STEPS * len(priced) + (len(priced) if every else 0)
        if not every:
            assert len(taken) == PLAIN_STEPS * len(priced)


def test_costs_set_by_hand_take_no_third_plain_step():
    """No price is booked then: two plain steps in a row end the measurement."""
    reg, taken = loaded(costs={1: 1.1, 2: 1.2, 3: 1.3}), 0
    for _ in range(4 * PLAIN_EVERY - 1):
        k, plain = reg.choose(1)
        taken += plain
        if plain:
            reg.observe_plain(1, 1.0)
        else:
            reg.observe_cycle(1, k, [k], 1.1, [False])
    assert taken == 3 * PLAIN_STEPS


def test_expected_tokens_and_rates_follow_the_chain():
    reg = loaded(costs={1: 1.06, 2: 1.12, 3: 1.18})
    assert reg.expected_committed(0) == 1.0
    assert reg.expected_committed(3) == pytest.approx(1 + 0.9 + 0.72 + 0.504)
    assert reg.rate(1, 0) == 1.0
    assert reg.rate(1, 3) == pytest.approx(3.124 / 1.18)
    # Unmeasured depth: the plain step plus its head calls.
    reg.cycle_cost.pop((1, 2))
    assert reg.cost(1, 2) == pytest.approx(1 + 2 * HEAD_SHARE)
    assert reg.choose(1) == (3, False)
    # A chain that dies at the first position still adds a little at
    # depth 3 for cheap head calls; a dear depth 3 makes the shallow
    # cycle best.
    reg.acceptance = [0.2, 0.9, 0.9]
    assert reg.choose(1) == (3, False)
    reg.cycle_cost.update({(1, 2): 1.5, (1, 3): 1.6})
    assert reg.choose(1) == (1, False)


def test_nothing_measured_takes_a_plain_step_then_the_cap():
    reg = Regulator(3)
    assert reg.cost(1, 1) is None and reg.rate(1, 1) is None
    # The price every cycle is held against comes first, then the cap.
    assert reg.choose(1) == (0, True)
    price_plain(reg, 1, 0.010)
    assert reg.choose(1) == (3, False)
    reg.observe_cycle(1, 3, [2], 0.012, [True])
    assert reg.plain_cost == {1: 0.010} and reg.cycle_cost == {(1, 3): 0.012}
    # Each observation is smoothed into the prior, the first one too: one
    # refused draft is no verdict on the head.
    assert reg.acceptance == pytest.approx(
        [
            p + EMA * (held - p)
            for p, held in zip((0.87, 0.79, 0.74), (1, 1, 0), strict=True)
        ]
    )
    second = reg.acceptance[1]
    reg.observe_cycle(1, 3, [0], 0.012, [True])
    assert reg.acceptance[0] < 0.87 and reg.acceptance[1] == second
    assert reg.tokens_saved == 2


def test_a_row_cut_by_its_limit_gives_no_verdict():
    """Each row of a cycle adds its own verdicts: a row whose limit ended
    the cycle says nothing of the position after its accepted drafts."""
    reg = loaded(width=2, costs={3: 1.2})
    reg.observe_cycle(2, 3, [1, 0], 1.2, [False, True])
    assert reg._seen == [2, 0, 0] and reg.tokens_saved == 1
    reg.observe_cycle(2, 3, [3, 1], 1.2, [False, True])
    assert reg._seen == [4, 2, 1] and reg.tokens_saved == 5


def test_costs_and_park_are_per_width():
    """A cycle over four rows is held against the plain step over four
    rows: a width that loses parks by itself, and a row alone keeps its
    depth."""
    reg = loaded(costs={3: 1.18})
    reg.measure = True
    reg.plain_cost[4] = 1.3
    reg.cycle_cost[(4, 3)] = 3.6
    assert reg.rate(1, 3) == pytest.approx(3.124 / 1.18)
    assert reg.rate(4, 0) == pytest.approx(4 / 1.3)
    assert reg.rate(4, 3) == pytest.approx(4 * 3.124 / 3.6)
    # A width never stepped has no price: a plain step first, then the cap.
    assert reg.cost(2, 3) is None and reg.choose(2) == (0, True)
    price_plain(reg, 2, 0.010)
    assert reg.choose(2) == (3, False)
    reg.cycle_cost.update({(4, 1): 3.4, (4, 2): 3.5})
    lose(reg, 4, 3, 3.6, PARK_AFTER)
    assert reg.parked[4] and not reg.parked[1] and not reg.parked[2]
    # The park and every step of the parked width count as depth 0 chosen
    # last; a cycle of another width in between is its own depth.
    assert reg.depth_last == 0
    reg.acceptance = [0.9, 0.8, 0.7]
    assert reg.choose(1)[0] >= 1 and reg.depth_last >= 1
    assert reg.choose(4) == (0, False) and reg.depth_last == 0
    assert reg.choose(1)[0] >= 1
    described = reg.describe()
    assert described["parked"] == {1: False, 2: False, 4: True}
    assert described["cooldown_left"] == {1: 0, 2: 0, 4: COOLDOWN_MIN}
    assert described["parks"] == {1: 0, 2: 0, 4: 1}
    assert described["reason"][1] is None and "cooldown" in described["reason"][4]
    assert described["cost_ms"]["plain"] == {1: 1000.0, 2: 10.0, 4: 1300.0}
    assert described["cost_ms"]["cycle"][1] == {3: 1180.0}
    assert described["cost_ms"]["cycle"][4][3] == 3600.0
    assert described["depth"][4] == 0 and described["depth"][1] >= 1
    # Only plain steps of the parked width count its cooldown down.
    for _ in range(COOLDOWN_MIN):
        reg.observe_plain(1, 1.0)
    assert reg.parked[4]
    for _ in range(COOLDOWN_MIN):
        reg.observe_plain(4, 1.3)
    assert not reg.parked[4]


def test_the_first_cycle_of_a_width_and_depth_is_no_cost():
    """It runs shapes no cycle ran before: the second replaces it."""
    reg = Regulator(3)
    price_plain(reg, 2, 0.010)
    estimate = reg.cost(2, 3)
    reg.observe_cycle(2, 3, [0, 0], 0.100, [True, True])
    assert reg.losses[2] == 0 and reg.cost(2, 3) == estimate
    assert reg.describe()["cost_ms"]["cycle"][2] == {3: 100.0}
    reg.observe_cycle(2, 3, [3, 3], 0.005, [False, False])
    assert reg.cost(2, 3) == 0.005 and reg.losses[2] == 0
    reg.observe_cycle(2, 3, [3, 3], 0.101, [False, False])
    assert reg.cost(2, 3) == pytest.approx(0.011)


def test_a_cycle_that_pays_ends_the_losing_streak():
    """The acceptance lags behind drafts that hold again: the plain step still counts
    as the faster one, and a few more losses did not make one streak of both."""
    reg = loaded(cap=1, acceptance=(0.1,), costs={1: 1.8})
    lose(reg, 1, 1, 1.8, PARK_AFTER - 1)
    reg.observe_cycle(1, 1, [1], 1.8, [False])
    assert reg.losses[1] == 0 and reg.rate(1, 1) < reg.rate(1, 0)
    lose(reg, 1, 1, 1.8, PARK_AFTER - 1)
    assert not reg.parked[1]
    lose(reg, 1, 1, 1.8)
    assert reg.parked[1]


def test_losses_park_and_the_cooldown_doubles_until_a_win():
    reg = loaded(costs={1: 1.1, 2: 1.15, 3: 1.2}, acceptance=USELESS)

    def pause():
        """The steps of the park, then the steps up to the next probe."""
        steps = reg.cooldown[1]
        for _ in range(steps):
            assert reg.parked[1] and reg.choose(1) == (0, False)
            reg.observe_plain(1, 1.0)
        assert not reg.parked[1]
        for _ in range(PROBE_EVERY):
            if reg.choose(1)[0]:
                return steps
            reg.observe_plain(1, 1.0)
        raise AssertionError("no probe came")

    lose(reg, 1, 3, 1.2, PARK_AFTER - 1)  # one token in 1.2 steps' time
    assert not reg.parked[1] and reg.losses[1] == PARK_AFTER - 1
    lose(reg, 1, 3, 1.2)
    assert reg.parked[1] and reg.parks[1] == 1
    assert reg.describe()["cooldown_left"][1] == COOLDOWN_MIN
    assert pause() == COOLDOWN_MIN
    lose(reg, 1, 3, 1.2, PARK_AFTER)
    assert pause() == 2 * COOLDOWN_MIN
    # A depth that wins ends the streak and resets the ladder.
    for _ in range(PARK_AFTER - 1):
        reg.observe_cycle(1, 3, [3], 1.2, [False])
    assert reg.losses[1] == 0
    for _ in range(100 * PARK_AFTER):
        if not reg.parked[1]:
            lose(reg, 1, 3, 1.2)
    assert reg.cooldown[1] == COOLDOWN_MIN
    for _ in range(6):
        pause()
        lose(reg, 1, 3, 1.2, PARK_AFTER)
    assert reg.cooldown[1] == COOLDOWN_MAX


def test_a_part_that_drafts_less_than_asked_gets_a_price_at_the_depth_asked():
    """It hands out one draft whatever it is asked. The position after it adds
    no token, so a deeper choice is worth no more, and where the cycles lose
    the plain step runs."""
    for seconds, wins in ((0.012, True), (0.020, False)):
        reg = Regulator(3)
        depths = []
        for n in range(1000):
            k, _due = reg.choose(1)
            depths.append(k)
            if k == 0:
                reg.observe_plain(1, 0.010)
            else:
                held = n % 2
                refused = [not held]
                reg.observe_cycle(1, k, [held], seconds, refused, ["mtp"], [1], True)
        assert (depths.count(0) < 100) == wins and (depths.count(0) > 800) != wins
        assert reg.expected_committed(3) < 1.7


def test_a_row_its_limit_ended_gives_no_verdict_on_a_shorter_draft():
    """Two of three drafts asked for came and one was committed: the second
    was never compared, the third never handed out."""
    reg = loaded(costs={3: 1.2})
    reg.observe_cycle(1, 3, [1], 1.2, [False], ["mtp"], [2], True)
    assert reg._seen == [1, 0, 0]
    reg.observe_cycle(1, 3, [2], 1.2, [False], ["mtp"], [2], True)
    assert reg._seen == [2, 1, 1] and reg.acceptance[2] == pytest.approx(0.7 * 15 / 16)
    # Beside a copy k is the block, so nobody knows what the head was asked for.
    reg = loaded(costs={3: 1.2}, width=2)
    reg.observe_cycle(2, 16, [16, 1], 1.2, [False] * 2, ["lookup", "mtp"], [16, 1])
    assert reg._seen == [1, 0, 0]
    # Nor of a part on its own depth, whose longest draft k is.
    reg = loaded(costs={3: 1.2}, width=2)
    reg.observe_cycle(2, 3, [3, 1], 1.2, [False] * 2, ["mtp"] * 2, [3, 1])
    assert reg._seen == [2, 1, 1]


def test_a_shorter_draft_that_wins_ends_the_doubling_of_the_pause():
    """Two tokens in 1.1 plain steps, at the depth that was asked for."""
    reg = loaded(costs={3: 1.1})
    reg._next_cooldown[1] = 4 * COOLDOWN_MIN
    reg.observe_cycle(1, 3, [1], 1.1, [False], ["mtp"], [1], True)
    assert reg._next_cooldown[1] == COOLDOWN_MIN


def test_a_neighbour_is_probed_now_and_then():
    reg = loaded(costs={1: 1.06, 2: 1.12, 3: 1.18})
    depths = [reg.choose(1)[0] for _ in range(2 * PROBE_EVERY)]
    assert depths.count(3) == 2 * PROBE_EVERY - 2 and 2 in depths


def test_both_neighbours_of_a_depth_get_a_new_price():
    """Depth 2 runs. The price of depth 1 is from a long context before, that
    of depth 3 from a short one."""
    costs = {1: 0.0105, 2: 0.0125, 3: 0.0145}
    reg = loaded(costs={1: 0.016, 2: 0.0125, 3: 0.012}, plain=0.010)
    reg.measure = True
    depths = drive(
        reg, 60 * PLAIN_EVERY, plain=0.010, cycle=costs.get, holds=lambda n: 2
    )
    assert depths.count(2) > 0.9 * len(depths)
    for depth in (1, 3):
        assert reg.cost(1, depth) == pytest.approx(costs[depth], rel=0.1)


def test_lookup_rows_feed_the_cost_but_not_the_acceptance():
    """Rows a lookup drafted: the cycle's cost is measured at the block that
    ran, the acceptance table stays the head's, and the head's rows of a
    mixed cycle are judged on their own - the lookup has a gate of its own.
    A cycle the regulator did not choose counts a park down, and a 0 from
    `choose` says whether it is a measured plain step or a park."""
    reg = loaded(costs={1: 1.2, 2: 1.2, 3: 1.2}, width=2, acceptance=USELESS)
    reg.observe_cycle(2, 3, [0, 0], 1.2, [True, True], sources=["lookup", "mtp"])
    # The head's row: one token at the price of 1.2 plain steps, a loss.
    assert reg._seen == [1, 0, 0] and reg.losses[2] == 1
    reg.observe_cycle(2, 3, [0, 0], 1.2, [True, True], sources=["mtp", None])
    assert reg._seen == [2, 0, 0] and reg.losses[2] == 2
    table = list(reg.acceptance)
    reg.measure = True
    reg.observe_cycle(1, 8, [5], 0.02, [True], sources=["lookup"])
    costs = reg.describe()["cost_ms"]
    assert costs.get("copies") == {1: {8: 20.0}} and (1, 8) not in reg.cycle_cost
    assert reg.acceptance == table
    assert reg.tokens_saved == 5 and reg.losses[1] == 0
    assert reg.describe().get("sources") == {
        1: {"lookup": 1},
        2: {"lookup": 1, "mtp": 2},
    }
    reg.parked[1], reg.cooldown[1] = True, 2
    reg.tick(1)
    assert reg.parked[1] and reg.cooldown[1] == 1
    reg.tick(1)
    assert not reg.parked[1]
    reg = Regulator(3)
    assert reg.choose(1) == (0, True)  # nothing measured: a plain step to measure
    price_plain(reg, 1, 1.0)
    assert reg.choose(1) == (3, False)
    reg.parked[1] = True
    assert reg.choose(1) == (0, False)
    reg.parked[1] = False
    chosen = [reg.choose(1) for _ in range(PLAIN_EVERY)]
    assert chosen.count((0, True)) == PLAIN_STEPS and (0, False) not in chosen
    # Without a head there is no depth to pick, and no acceptance to report.
    reg.applies_to = None
    assert reg.choose(1) == (0, False)
    described = reg.describe()
    assert described.get("applies_to", "mtp") is None
    assert described["rate"] is None and described["acceptance_by_position"] is None


def test_a_head_that_loses_beside_a_copying_row_parks_and_comes_back():
    """Every cycle of the width has a lookup row whose copies hold, beside a
    head row that holds nothing. The head's row is judged on its own: the
    head is asked in the probes only and the width parks after PARK_AFTER
    such cycles, the cycles the lookup drafts alone count the park down, and
    the head is asked again."""
    reg = loaded(costs={1: 1.2, 2: 1.2, 3: 1.2}, width=2, acceptance=USELESS)

    measured = 0

    def step():
        nonlocal measured
        k, plain = reg.choose(2)
        if plain:
            measured += 1
            reg.observe_plain(2, 1.0)
        elif k:
            reg.observe_cycle(2, 3, [3, 0], 1.2, [False, True], ["lookup", "mtp"])
        else:
            reg.observe_cycle(2, 3, [3, 0], 1.2, [False, False], ["lookup", None])
            reg.tick(2)
        return k

    asked = 0
    for _ in range(100 * PARK_AFTER):
        if not reg.parked[2]:
            asked += step() > 0
    assert asked == PARK_AFTER and reg.parks[2] == 1
    # The lookup drafts at depth 0: the plain step is measured in between.
    assert measured >= PARK_AFTER // PROBE_CYCLES - 1
    for _ in range(COOLDOWN_MIN):
        assert reg.parked[2] and step() == 0
    assert not reg.parked[2] and reg.losses[2] == 0
    assert any(step() for _ in range(PROBE_EVERY)) and reg.losses[2] > 0


def test_a_mixed_cycle_prices_the_heads_rows_at_their_own_depth():
    """A copy of 16 makes the block dear; the head's row beside it holds 2
    of its 3 drafts. Priced at its own depth the head wins. At the block's
    price it would lose and park, though without it the row commits one
    token in the same block."""
    reg = loaded(costs={3: 1.3, 16: 3.5}, width=2)
    for _ in range(PARK_AFTER):
        reg.observe_cycle(
            2,
            16,
            [16, 2],
            3.5,
            [False, True],
            sources=["lookup", "mtp"],
            lengths=[16, 3],
        )
    assert reg.losses[2] == 0 and not reg.parked[2]


def beside_a_copy(reg, width, steps, plain, head, mixed, holds, copies=True, seen=None):
    """`steps` steps of `width` rows as the engine runs them while one row
    copies 16 tokens a cycle beside the head's rows: a measured plain step
    when one is due; the copy alone while the head is parked; a cycle the
    head drafts alone when its own price is due (the copying row keeps none
    of the head's drafts); else a mixed cycle. `plain` is the wall time of
    a plain step (or `plain(step)`), `head(step, k)` that of a cycle the
    head drafts alone, `holds` the drafts each head row
    keeps (or `holds(step, k)`). `copies` False: the lookup finds nothing,
    every cycle is the head's and a parked step is plain - the head alone.
    `seen` collects (what ran, depth) per step. The parks after each step."""
    parks = []
    rows = holds
    for step in range(steps):
        k, due = reg.choose(width)
        if callable(rows):
            holds = rows(step, k)
        if due or (k == 0 and not copies):
            reg.observe_plain(width, plain(step) if callable(plain) else plain)
            ran = "plain"
        elif k == 0:
            nothing = [0] * (width - 1)
            reg.observe_cycle(
                width,
                16,
                [16, *nothing],
                mixed,
                [False] * width,
                ["lookup", *[None] * (width - 1)],
                [16, *nothing],
            )
            reg.tick(width)
            ran = "copy"
        elif not copies or reg.price_due(width, k):
            kept = [0, *holds]
            reg.observe_cycle(
                width, k, kept, head(step, k), [m < k for m in kept], ["mtp"] * width
            )
            ran = "head"
        else:
            reg.observe_cycle(
                width,
                16,
                [16, *holds],
                mixed,
                [False, *[m < k for m in holds]],
                ["lookup", *["mtp"] * (width - 1)],
                [16, *[k] * (width - 1)],
            )
            ran = "mixed"
        if seen is not None:
            seen.append((ran, k))
        parks.append(reg.parks[width])
    return parks


# One depth, so the depth the regulator picks does not move the price.
@pytest.mark.parametrize(
    "width,head,holds,parked",
    [
        # Seven head rows keep 3 drafts: 10 tokens in 1.2 plain steps win;
        # at the unmeasured estimate (1.45 plain steps) they would lose.
        (8, 0.12, [1, 1, 1, 0, 0, 0, 0], False),
        # One head row keeps its draft: 2 tokens in 2.2 plain steps lose;
        # at the estimate (1.11 plain steps) they would win.
        (2, 0.22, [1], True),
    ],
)
def test_beside_a_copying_row_the_head_is_judged_at_its_own_measured_price(
    width, head, holds, parked
):
    """Every cycle of the width has a row that copies: the head's verdict
    uses the price of a cycle it drafted alone, which the regulator has
    the head run now and then; a mixed cycle measures only its own block."""
    reg = Regulator(1)
    parks = beside_a_copy(
        reg, width, 12 * PARK_AFTER, 0.1, lambda step, k: head, 0.3, holds
    )
    assert (parks[-1] > 0) is parked
    assert reg.cost(width, 1) == pytest.approx(head)
    assert reg.describe()["cost_ms"].get("copies") == {width: {16: 300.0}}


def test_the_heads_own_price_follows_the_context_while_rows_copy():
    """The head's cycle grows dear as the context grows: its price is
    measured again every PRICE_EVERY steps, and the head parks once the
    price says it loses - not before."""
    reg = Regulator(1)
    rise = 3 * PRICE_EVERY
    parks = beside_a_copy(
        reg,
        8,
        rise + 8 * PRICE_EVERY + PARK_AFTER,
        0.1,
        lambda step, k: 0.12 if step < rise else 0.3,
        0.3,
        [1, 1, 1, 0, 0, 0, 0],
    )
    assert parks[rise] == 0 and parks[-1] > 0


def parks_after(at, steps, head, holds=(1,), width=2):
    """Parks from step `at` on, beside a copy and alone (the same rows with
    no copy), one depth, the plain step 0.1."""
    out = {}
    for copies in (True, False):
        parks = beside_a_copy(
            Regulator(1), width, steps, 0.1, head, 0.3, list(holds), copies
        )
        out[copies] = parks[-1] - (parks[at - 1] if at else 0)
    return out


def test_a_price_that_falls_during_a_park_is_measured_again_as_it_ends():
    """A losing head's own cycle gets cheap while its width is parked (its
    row starts a short request): the park ends with the price measured
    anew, so beside a copy the head does not park again (alone, where the
    cost follows every cycle, it does once)."""
    fall = 4000
    after = parks_after(fall, 12000, lambda step, k: 0.32 if step < fall else 0.12)
    assert after[True] == 0


@pytest.mark.parametrize(
    "slow",
    [lambda n: n == 2, lambda n: n == 10, lambda n: n % 3 == 2],
    ids=["second", "tenth", "every-third"],
)
def test_one_slow_cycle_of_the_heads_own_is_not_its_price(slow):
    """A winning head's cycles alone take 2.5 times its price now and then -
    among the first three, among the refreshes, or every third: beside a
    copy no such cycle becomes the price, the median of three, and the
    head never parks."""
    calls = []

    def head(step, k):
        calls.append(step)
        return 0.30 if slow(len(calls)) else 0.12

    parks = beside_a_copy(Regulator(1), 2, 4000, 0.1, head, 0.3, [1])
    assert parks[-1] == 0


def test_the_heads_own_cycle_is_judged_at_its_price_beside_a_copy():
    """Where rows copy, the head's price is the median of the cycles it ran
    alone, not the smoothed cost: after a slow second cycle the two part,
    and the head, which wins at its price, takes no loss."""
    reg = Regulator(1)
    assert reg.choose(2) == (0, True)
    price_plain(reg, 2, 0.1)
    reg.observe_cycle(2, 16, [16, 1], 0.3, [False, False], ["lookup", "mtp"], [16, 1])
    for seconds in (0.12, 0.30, 0.12, 0.12):
        reg.observe_cycle(2, 1, [0, 1], seconds, [True, False], ["mtp", "mtp"])
    assert reg.cycle_cost[(2, 1)] > 0.25 and reg.cost(2, 1) == pytest.approx(0.12)
    assert reg.losses[2] == 0


def until_a_park(reg):
    """Steps of two rows, one of them copying, until the losing head parks."""
    for _ in range(100 * PARK_AFTER):
        beside_a_copy(reg, 2, 1, 0.1, lambda step, k: 0.22, 0.3, [1])
        if reg.parked[2]:
            return
    raise AssertionError("the head never parked")


def test_a_park_ends_with_the_plain_step_and_the_heads_price_measured_again():
    """A park the copies ran through measured no plain step: as it ends, a
    plain step is due first and is the price whole, then a cycle of the
    head's alone - what both cost before the park is no evidence for the
    context after it."""
    reg = Regulator(1)
    until_a_park(reg)
    while reg.parked[2]:
        assert reg.choose(2) == (0, False)
        reg.observe_cycle(2, 16, [16, 0], 0.3, [False, False], ["lookup", None])
        reg.tick(2)
    assert reg.choose(2) == (0, True)
    # /health reads the width between the park's end and its plain step.
    health = reg.describe()
    assert health["rate"][2][0] is None and 2 not in health["cost_ms"]["plain"]
    price_plain(reg, 2, 0.2)
    assert reg.plain_cost[2] == 0.2
    k, plain = reg.choose(2)
    assert k == 1 and not plain and reg.price_due(2, k)
    assert reg.cost(2, k) == pytest.approx(0.2 * (1 + 2 * HEAD_SHARE))


def test_a_plain_step_that_grows_dear_during_a_park_is_the_price_after_it():
    """The plain step doubles while the head is parked and rows copy: no
    plain step runs in the park, and the one as it ends is the price,
    whole. Against it the head wins and parks no more."""
    reg = Regulator(1)
    until_a_park(reg)
    parks = beside_a_copy(reg, 2, 2000, 0.2, lambda step, k: 0.25, 0.3, [1])
    assert parks[-1] == 1 and not reg.parked[2]
    assert reg.plain_cost[2] == pytest.approx(0.2)


def test_a_head_alone_measures_the_plain_step_anew_as_a_park_ends():
    """The head alone measures every parked step plain, smoothed into what
    the plain step cost before the park: that is no price after it."""
    reg = Regulator(1)
    for _ in range(100 * PARK_AFTER):
        if not reg.parked[1]:
            drive(reg, 1, 0.1, lambda k: 0.25, lambda n: 0)
    assert reg.parked[1]
    while reg.parked[1]:
        drive(reg, 1, 0.2, lambda k: 0.25, lambda n: 0)
    assert 1 not in reg.plain_cost and reg.describe()["cost_ms"]["cycle"] == {}
    assert reg.choose(1) == (0, True)
    price_plain(reg, 1, 0.2)
    assert reg.plain_cost[1] == 0.2


def test_one_plain_step_early_in_a_park_keeps_no_old_plain_price():
    """Beside a copy, the lookup finds nothing once, at the park's first
    step, and the plain step grows dear behind it: the park ends without a
    plain price, and a plain step measures it."""
    reg = Regulator(1)
    until_a_park(reg)
    assert reg.choose(2) == (0, False)
    reg.observe_plain(2, 0.12)
    while reg.parked[2]:
        assert reg.choose(2) == (0, False)
        reg.observe_cycle(2, 16, [16, 0], 0.3, [False, False], ["lookup", None])
        reg.tick(2)
    assert 2 not in reg.plain_cost and reg.choose(2) == (0, True)
    price_plain(reg, 2, 0.2)
    assert reg.plain_cost[2] == 0.2


def test_a_missed_price_is_due_again_after_price_every_steps():
    """A cycle alone in which the head drafted nothing at k booked no price:
    the copies do not wait on it for the next PRICE_EVERY - 1 steps of the
    width, and then it is asked for again."""
    reg = Regulator(1)
    assert reg.choose(2) == (0, True)
    price_plain(reg, 2, 0.1)
    reg.observe_cycle(2, 16, [16, 1], 0.3, [False, False], ["lookup", "mtp"], [16, 1])
    k, plain = reg.choose(2)
    assert k == 1 and not plain and reg.price_due(2, k)
    reg.price_missed(2, k)
    for _ in range(PRICE_EVERY - 1):
        reg.choose(2)
        assert not reg.price_due(2, k)
    reg.choose(2)
    assert reg.price_due(2, k)


def test_beside_a_copy_at_three_depths_the_head_runs_alone_rarely():
    """Cap 3, a head row that keeps up to three drafts beside a row that
    copies: the cycles the head runs alone - to price the depth it runs
    and the neighbour it probes - are a small share, each run of them
    short, and the lookup comes back after every one."""
    rng = random.Random(0)
    seen = []
    beside_a_copy(
        Regulator(3),
        2,
        100 * PRICE_EVERY,
        0.1,
        lambda step, k: 0.1 * (1.1 + 0.08 * k),
        0.3,
        lambda step, k: [min(k, rng.choice([0, 1, 2, 3, 3]))],
        seen=seen,
    )
    cycles = [(ran, k) for ran, k in seen if ran in ("head", "mixed")]
    alone = [k for ran, k in cycles if ran == "head"]
    # 4.8 % in this run (2026-12-06, M4 Pro 64 GB): a refresh per PRICE_EVERY
    # steps, a probe per PROBE_EVERY cycles.
    assert len(alone) < 0.08 * len(cycles)
    assert len(set(alone)) >= 2
    runs = "".join("h" if ran == "head" else "m" for ran, _ in cycles).split("m")
    assert max(map(len, runs)) <= PRICE_SAMPLES + 1
    assert cycles[-1][0] == "mixed"


def test_a_cycle_with_a_copy_is_no_price_of_the_heads():
    """A copy of three beside the head's three: the block is as wide as the
    head's own, but its time goes to the copies' costs. With no price the
    head measured itself, its row gets no verdict, even where the estimate
    would call it a loss."""
    reg = Regulator(3)
    price_plain(reg, 2, 0.1)
    for _ in range(PARK_AFTER + 2):
        reg.observe_cycle(2, 3, [3, 0], 0.5, [False, True], ["lookup", "mtp"], [3, 3])
    costs = reg.describe()["cost_ms"]
    assert costs["cycle"] == {} and costs.get("copies") == {2: {3: 500.0}}
    assert reg.losses[2] == 0 and not reg.parked[2]


def test_fixed_depth_neither_regulates_nor_parks():
    reg = loaded(costs={3: 1.2})
    reg.fixed = 2
    for _ in range(2 * PARK_AFTER):
        assert reg.choose(1) == (2, False)
        lose(reg, 1, 2, 1.2)
    assert not reg.parked[1]


def test_engine_parks_on_a_losing_proposer_and_returns_after_the_cooldown():
    model = tiny_qwen35()
    prompt = [3, 7, 11, 13]
    # A probe of PROBE_CYCLES every PROBE_EVERY steps up to the park, the park,
    # and the first probe behind it.
    n = PARK_AFTER // PROBE_CYCLES * PROBE_EVERY + COOLDOWN_MIN + 2 * PROBE_EVERY
    truth = plain_transcript(model, prompt, n)
    oracle = OracleProposer(lambda call: 0)  # never a draft that holds
    engine = run_speculative(model, oracle)
    with engine:
        reg = engine.speculator.regulator
        reg.measure = False
        reg.plain_cost = {1: 1.0}
        reg.acceptance = list(USELESS)
        reg.cycle_cost = {(1, k): 1.2 for k in (1, 2, 3)}
        start = engine.health()["speculative"]["cycles"]
        oracle.start(truth)
        out = collect(engine.submit(GenerationRequest(prompt, max_tokens=n)))
        h = engine.health()["speculative"]
    assert out == truth
    # PARK_AFTER losing cycles, plain steps through the cooldown, then cycles
    # again - and the row still ends with the plain transcript.
    assert h["regulator"]["parks"][1] == 1 and not h["parked"]
    assert h["plain_steps"] >= COOLDOWN_MIN
    assert h["cycles"] - start > PARK_AFTER
    assert h["regulator"]["acceptance_by_position"][0] < 0.5
    assert h["max_depth"] == 3


def test_engine_parks_a_width_and_keeps_cycling_alone():
    """Two rows whose cycles lose park the two-row width; a row alone keeps
    its cycles, and the park is the width's in health."""
    model = tiny_qwen35()
    a, b = [3, 7, 11, 13], [5, 9, 13, 17]
    n = PARK_AFTER // PROBE_CYCLES * PROBE_EVERY + 40
    requests = [GenerationRequest(p, max_tokens=n) for p in (a, b)]
    ta, tb = (tokens_of(e) for e in plain_rows(model, requests))
    solo = plain_transcript(model, a, 12)
    oracle = OracleProposer(lambda call: 0)  # never a draft that holds
    engine = run_speculative(model, oracle)
    with engine:
        reg = engine.speculator.regulator
        reg.measure = False
        reg.plain_cost = {1: 1.0, 2: 1.0}
        reg.acceptance = list(USELESS)
        reg.cycle_cost = {(w, k): c for w, c in ((1, 0.9), (2, 1.2)) for k in (1, 2, 3)}
        start = engine.health()["speculative"]
        oracle.start({a[-1]: [ta], b[-1]: [tb]})
        sa, sb = submit_together(engine, requests)
        oa, ob = collect(sa), collect(sb)
        h = engine.health()["speculative"]
        assert h["regulator"]["parks"] == {1: 0, 2: 1}
        assert h["regulator"]["parked"] == {1: False, 2: True}
        two = h["by_width"][2]
        assert two["cycles"] - start["by_width"][2]["cycles"] == PARK_AFTER
        assert two["parked"] and two["cooldown_left"] > 0
        assert "cooldown" in two["reason"] and "batch width 2" in h["reason"]
        assert h["parked"]
        # The parked width ended on plain steps: the depth chosen last is 0,
        # in health and in the gauge.
        assert h["depth"] == 0
        gauge = 'mlx_beam_speculative_depth{model="m"} 0'
        assert gauge in render(engine.health(), "m").splitlines()
        # A depth-3 cycle alone costs less than a plain step here: no loss.
        oracle.start(solo)
        alone = h["by_width"][1]["cycles"]
        out = collect(engine.submit(GenerationRequest(a, max_tokens=12)))
        h = engine.health()["speculative"]
    assert h["by_width"][1]["cycles"] > alone
    assert h["regulator"]["parked"] == {1: False, 2: True}
    assert (oa, ob, out) == (ta, tb, solo)


def test_plain_steps_the_regulator_did_not_choose_leave_the_depth():
    """The depth in health is the regulator's last choice: a chosen cycle
    that did not run (nobody drafted) and a batch the exact mode holds back
    step plainly and leave it, in health and in the gauge."""
    model = tiny_qwen35()
    oracle = OracleProposer(lambda call: 3)
    engine = run_speculative(model, oracle, exact_verify="positions")
    with engine:
        start = engine.health()["speculative"]
        oracle.start([])  # unscripted: every propose drafts nothing
        collect(engine.submit(GenerationRequest([2, 6, 4], max_tokens=12)))
        alone = engine.health()["speculative"]
        requests = [
            GenerationRequest(p, max_tokens=12)
            for p in ([3, 7, 11, 13], [5, 9, 13, 17])
        ]
        for stream in submit_together(engine, requests):
            collect(stream)
        pair = engine.health()["speculative"]
        gauge = render(engine.health(), "m").splitlines()
    assert alone["cycles"] == start["cycles"]
    assert alone["plain_steps"] > start["plain_steps"]
    assert alone["depth"] == alone["regulator"]["depth"][1] >= 1
    two = pair["by_width"][2]
    assert two["cycles"] == 0 and two["plain_steps"] > 0
    assert pair["depth"] == alone["depth"]
    assert f'mlx_beam_speculative_depth{{model="m"}} {alone["depth"]}' in gauge

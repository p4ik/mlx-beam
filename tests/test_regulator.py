"""The depth regulator: rates from measured acceptance and cost per batch
width, parking on losses with a doubling cooldown, and the engine following
it."""

import pytest

from mlx_beam.api.metrics import render
from mlx_beam.engine import GenerationRequest
from mlx_beam.engine.regulator import (
    COOLDOWN_MAX,
    COOLDOWN_MIN,
    HEAD_SHARE,
    PARK_AFTER,
    PLAIN_EVERY,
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


def lose(reg, width, k, cost, times=1):
    """Cycles in which no row's draft held."""
    for _ in range(times):
        reg.observe_cycle(width, k, [0] * width, cost, [True] * width)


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
    reg.observe_plain(1, 0.010)
    assert reg.choose(1) == (3, False)
    reg.observe_cycle(1, 3, [2], 0.012, [True])
    assert reg.plain_cost == {1: 0.010} and reg.cycle_cost == {(1, 3): 0.012}
    # First observation sets a position, later ones smooth it; the chain
    # broke at position 3, so it stays at its prior.
    assert reg.acceptance[:2] == [1.0, 1.0] and reg.acceptance[2] == 0.0
    reg.observe_cycle(1, 3, [0], 0.012, [True])
    assert reg.acceptance[0] < 1.0 and reg.acceptance[1] == 1.0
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
    reg.observe_plain(2, 0.010)
    assert reg.choose(2) == (3, False)
    # Sixteen tokens in 3.6 against four in 1.3: a win, the count starts again.
    lose(reg, 4, 3, 3.6, PARK_AFTER - 1)
    reg.observe_cycle(4, 3, [3, 3, 3, 3], 3.6, [False] * 4)
    assert reg.losses[4] == 0 and not reg.parked[4]
    lose(reg, 4, 3, 3.6, PARK_AFTER)
    assert reg.parked[4] and not reg.parked[1] and not reg.parked[2]
    # The park and every step of the parked width count as depth 0 chosen
    # last; a cycle of another width in between is its own depth.
    assert reg.depth_last == 0
    assert reg.choose(1)[0] >= 1 and reg.depth_last >= 1
    assert reg.choose(4) == (0, False) and reg.depth_last == 0
    assert reg.choose(1)[0] >= 1
    described = reg.describe()
    assert described["parked"] == {1: False, 2: False, 4: True}
    assert described["cooldown_left"] == {1: 0, 2: 0, 4: COOLDOWN_MIN}
    assert described["parks"] == {1: 0, 2: 0, 4: 1}
    assert described["reason"][1] is None and "plain steps" in described["reason"][4]
    assert described["cost_ms"]["plain"] == {1: 1000.0, 2: 10.0, 4: 1300.0}
    assert described["cost_ms"]["cycle"] == {1: {3: 1180.0}, 4: {3: 3600.0}}
    assert described["depth"][4] == 0 and described["depth"][1] >= 1
    # Only plain steps of the parked width count its cooldown down.
    for _ in range(COOLDOWN_MIN):
        reg.observe_plain(1, 1.0)
    assert reg.parked[4]
    for _ in range(COOLDOWN_MIN):
        reg.observe_plain(4, 1.3)
    assert not reg.parked[4]
    # The first cycle of a width and depth runs shapes no cycle ran before:
    # its time is no cost and no loss, the second replaces it.
    estimate = reg.cost(2, 3)
    reg.observe_cycle(2, 3, [0, 0], 0.100, [True, True])
    assert reg.losses[2] == 0 and reg.cost(2, 3) == estimate
    assert reg.describe()["cost_ms"]["cycle"][2] == {3: 100.0}
    reg.observe_cycle(2, 3, [0, 0], 0.005, [True, True])
    assert reg.cost(2, 3) == 0.005 and reg.losses[2] == 0
    reg.observe_cycle(2, 3, [0, 0], 0.101, [True, True])
    assert reg.cost(2, 3) == pytest.approx(0.011) and reg.losses[2] == 1


def test_losses_park_and_the_cooldown_doubles_until_a_win():
    reg = loaded(costs={3: 1.2})
    lose(reg, 1, 3, 1.2, PARK_AFTER - 1)  # one token in 1.2 steps' time
    assert not reg.parked[1] and reg.losses[1] == PARK_AFTER - 1
    lose(reg, 1, 3, 1.2)
    assert reg.parked[1] and reg.choose(1) == (0, False) and reg.parks[1] == 1
    assert reg.describe()["cooldown_left"][1] == COOLDOWN_MIN
    for _ in range(COOLDOWN_MIN):
        reg.observe_plain(1, 1.0)
    # Back in business - at the depth the lowered acceptance now favours.
    assert not reg.parked[1] and reg.choose(1)[0] >= 1
    lose(reg, 1, 3, 1.2, PARK_AFTER)
    assert reg.parked[1] and reg.cooldown[1] == 2 * COOLDOWN_MIN
    for _ in range(2 * COOLDOWN_MIN):
        reg.observe_plain(1, 1.0)
    # A winning cycle resets the ladder.
    reg.observe_cycle(1, 3, [2], 1.2, [True])
    assert reg.losses[1] == 0
    lose(reg, 1, 3, 1.2, PARK_AFTER)
    assert reg.cooldown[1] == COOLDOWN_MIN
    for _ in range(20):
        for _ in range(reg.cooldown[1]):
            reg.observe_plain(1, 1.0)
        lose(reg, 1, 3, 1.2, PARK_AFTER)
    assert reg.cooldown[1] == COOLDOWN_MAX


def test_a_neighbour_is_probed_now_and_then():
    reg = loaded(costs={1: 1.06, 2: 1.12, 3: 1.18})
    depths = [reg.choose(1)[0] for _ in range(2 * PROBE_EVERY)]
    assert depths.count(3) == 2 * PROBE_EVERY - 2 and 2 in depths


def test_lookup_rows_feed_the_cost_but_not_the_acceptance():
    """Rows a lookup drafted: the cycle's cost is measured at the block that
    ran, the acceptance table stays the head's, and the head's rows of a
    mixed cycle are judged on their own - the lookup has a gate of its own.
    A cycle the regulator did not choose counts a park down, and a 0 from
    `choose` says whether it is a measured plain step or a park."""
    reg = loaded(costs={3: 1.2}, width=2)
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
    reg.observe_plain(1, 1.0)
    assert reg.choose(1) == (3, False)
    reg.parked[1] = True
    assert reg.choose(1) == (0, False)
    reg.parked[1] = False
    chosen = [reg.choose(1) for _ in range(PLAIN_EVERY)]
    assert chosen.count((0, True)) == 1 and (0, False) not in chosen
    # Without a head there is no depth to pick, and no acceptance to report.
    reg.applies_to = None
    assert reg.choose(1) == (0, False)
    described = reg.describe()
    assert described.get("applies_to", "mtp") is None
    assert described["rate"] is None and described["acceptance_by_position"] is None


def test_a_head_that_loses_beside_a_copying_row_parks_and_comes_back():
    """Every cycle of the width is mixed: a lookup row whose copies hold
    beside a head row that holds nothing. The head's rows are judged on
    their own: the width parks after PARK_AFTER such cycles, the cycles the
    lookup drafts during the park count it down, and the head drafts again."""
    reg = loaded(costs={1: 1.2, 2: 1.2, 3: 1.2}, width=2)
    mixed = {"sources": ["lookup", "mtp"]}
    for _ in range(PARK_AFTER):
        k, plain = reg.choose(2)
        assert k >= 1 and not plain
        reg.observe_cycle(2, 3, [3, 0], 1.2, [False, True], **mixed)
    assert reg.parked[2] and reg.parks[2] == 1
    for _ in range(COOLDOWN_MIN):
        assert reg.choose(2) == (0, False)
        # The parked head is not asked: the lookup drafts alone.
        reg.observe_cycle(2, 3, [3, 0], 1.2, [False, False], ["lookup", None])
        reg.tick(2)
    assert not reg.parked[2] and reg.losses[2] == 0
    assert reg.choose(2)[0] >= 1
    reg.observe_cycle(2, 3, [3, 0], 1.2, [False, True], **mixed)
    assert reg.losses[2] == 1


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


def beside_a_copy(reg, width, steps, plain, head, mixed, holds):
    """`steps` steps of `width` rows as the engine runs them while one row
    copies 16 tokens a cycle beside the head's rows: a measured plain step
    when one is due; the copy alone while the head is parked; a cycle the
    head drafts alone when its own price is due (the copying row keeps none
    of the head's drafts); else a mixed cycle. `head(step)` is the wall time
    of a cycle the head drafts alone, `holds` the drafts each head row
    keeps. The parks after each step."""
    parks = []
    for step in range(steps):
        k, due = reg.choose(width)
        if due:
            reg.observe_plain(width, plain)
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
        elif reg.price_due(width, k):
            kept = [0, *holds]
            reg.observe_cycle(
                width, k, kept, head(step), [m < k for m in kept], ["mtp"] * width
            )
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
        reg, width, 4 * PARK_AFTER, 0.1, lambda step: head, 0.3, holds
    )
    assert (parks[-1] > 0) is parked
    assert reg.cost(width, 1) == pytest.approx(head)
    assert reg.describe()["cost_ms"].get("copies") == {width: {16: 300.0}}


def test_the_heads_own_price_follows_the_context_while_rows_copy():
    """The head's cycle grows dear as the context grows: its price is
    measured again every PROBE_EVERY cycles, and the head parks once the
    price says it loses - not before."""
    reg = Regulator(1)
    rise = 3 * PROBE_EVERY
    parks = beside_a_copy(
        reg,
        8,
        rise + 8 * PROBE_EVERY + PARK_AFTER,
        0.1,
        lambda step: 0.12 if step < rise else 0.3,
        0.3,
        [1, 1, 1, 0, 0, 0, 0],
    )
    assert parks[rise] == 0 and parks[-1] > 0


def test_a_cycle_with_a_copy_is_no_price_of_the_heads():
    """A copy of three beside the head's three: the block is as wide as the
    head's own, but its time goes to the copies' costs. With no price the
    head measured itself, its row gets no verdict, even where the estimate
    would call it a loss."""
    reg = Regulator(3)
    reg.observe_plain(2, 0.1)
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
    n = PARK_AFTER + COOLDOWN_MIN + 8
    truth = plain_transcript(model, prompt, n)
    oracle = OracleProposer(lambda call: 0)  # never a draft that holds
    engine = run_speculative(model, oracle)
    with engine:
        reg = engine.speculator.regulator
        reg.measure = False
        reg.plain_cost, reg.cycle_cost = {1: 1.0}, {(1, 3): 1.2}
        oracle.start(truth)
        out = collect(engine.submit(GenerationRequest(prompt, max_tokens=n)))
        h = engine.health()["speculative"]
    assert out == truth
    # PARK_AFTER losing cycles, then plain steps through the cooldown, then
    # cycles again - and the row still ends with the plain transcript.
    assert h["regulator"]["parks"][1] == 1
    assert h["plain_steps"] >= COOLDOWN_MIN
    assert h["cycles"] > PARK_AFTER
    assert h["regulator"]["acceptance_by_position"][0] < 0.5
    assert 1 <= h["depth"] <= 3 and h["max_depth"] == 3
    assert h["reason"] is None and not h["parked"]


def test_engine_parks_a_width_and_keeps_cycling_alone():
    """Two rows whose cycles lose park the two-row width; a row alone keeps
    its cycles, and the park is the width's in health."""
    model = tiny_qwen35()
    a, b = [3, 7, 11, 13], [5, 9, 13, 17]
    n = PARK_AFTER + 24
    requests = [GenerationRequest(p, max_tokens=n) for p in (a, b)]
    ta, tb = (tokens_of(e) for e in plain_rows(model, requests))
    solo = plain_transcript(model, a, 12)
    oracle = OracleProposer(lambda call: 0)  # never a draft that holds
    engine = run_speculative(model, oracle)
    with engine:
        reg = engine.speculator.regulator
        reg.measure = False
        reg.plain_cost = {1: 1.0, 2: 1.0}
        reg.cycle_cost = {(1, 3): 0.9, (2, 3): 1.2}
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
        assert "plain steps" in two["reason"] and "batch width 2" in h["reason"]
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

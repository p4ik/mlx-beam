"""Prefill calls sized by the time they take: small at first, then as large as
the time allows, shorter beside others than alone, and never wider than memory
has room for. The scheduler reads a clock that only the model calls move."""

import functools
import importlib

import mlx.core as mx
import mlx.nn as nn
import pytest

from mlx_beam._vendor.mlx_lm import utils
from mlx_beam._vendor.mlx_lm.generate import BatchGenerator, PromptProcessingBatch
from mlx_beam._vendor.mlx_lm.models import qwen3_5, qwen3_next
from mlx_beam._vendor.mlx_lm.models.cache import KVCache
from mlx_beam.engine import Engine, GenerationRequest, core
from tests.test_cli import serve_args
from tests.test_engine import TINY_QWEN35_WRAPPED
from tests.test_model_classes import collect
from tests.test_qwen4_ngram import LAYOUTS, streamed, write_checkpoint
from tests.test_speculative import (
    assert_plain,
    head_engine,
    plain_transcript,
    submit_together,
)
from tests.test_valve import GIB, MIB, Memory, Told, long_prompt, wide_llama
from tests.test_vendor_mlx_lm import TINY_HYBRID
from tests.test_vision_core import block, gemma_with_blocks, prompt_of

# The package exports a function of the same name.
generate = importlib.import_module("mlx_beam._vendor.mlx_lm.generate")
# What a pause of an answer and a call that nobody waits for may last; what is
# read with a price from the call before can take a little longer.
PAUSE_S, CALL_S, SLACK = 0.5, 1.0, 1.05


@pytest.fixture(autouse=True)
def room_for_every_call(monkeypatch):
    """An engine cuts its first call by what the warm-up took, which is far too much:
    the width of the calls here does not go by what is free on this Mac."""
    ample = functools.partial(core.PrefillValve, free=lambda: 900 * GIB, recommended=0)
    monkeypatch.setattr(core, "PrefillValve", ample)


def new_pace(seconds_per_token=None, context=0):
    """A pace that learns, or one that stays at the price given."""
    assert hasattr(core, "PrefillPace")  # the pace is the change
    pace = core.PrefillPace()
    if seconds_per_token is not None:
        hold(pace, seconds_per_token, context)
    return pace


def hold(pace, seconds_per_token, context=0):
    """The price stays, whatever the calls take."""
    pace.seconds_per_token, pace.context = seconds_per_token, context
    pace.observe = lambda *call: None


class Cheap(nn.Module):
    """Only fills its cache, so that a prompt of 100,000 tokens is no work."""

    def make_cache(self):
        return [KVCache()]

    def __call__(self, tokens, cache):
        rows, width = tokens.shape
        cache[0].update_and_fetch(*[mx.zeros((rows, 1, width, 1))] * 2)
        return mx.zeros((rows, width, 64))


class Machine:
    """The clock of the scheduler. A prefill call takes 50 ms and 0.2 ms a token,
    more behind a long context, and a decode step 10 ms."""

    FIXED_S, TOKEN_S, CONTEXT_S, STEP_S = 0.05, 2e-4, 2e-9, 0.01
    # What a call takes for each token before it, however few it reads, and what each
    # of its tokens takes for the others in it.
    BEFORE_S, WITHIN_S = 0.0, 0.0

    def __init__(self, monkeypatch, slower=1):
        self.now, self.slower = 100.0, slower
        # (width, rows, seconds) of each prefill call, when each step ended.
        self.calls, self.steps = [], []
        monkeypatch.setattr(generate, "time", self)

    def as_glm(self):
        """The times of GLM-4.7-Flash, whose calls unpack every key before them
        (2026-12-25, M5 Ultra)."""
        self.FIXED_S, self.TOKEN_S, self.BEFORE_S = 0.048, 7.3e-5, 7.9e-6
        self.CONTEXT_S = self.WITHIN_S = 3.9e-8
        return self

    def perf_counter(self):
        return self.now

    def generator(self, **kwargs):
        machine = self

        class TimedPrompts(PromptProcessingBatch):
            def prompt(self, tokens):
                rows, width = len(tokens), max(map(len, tokens))
                context = max(map(len, self.tokens))
                super().prompt(tokens)
                price = machine.TOKEN_S + machine.CONTEXT_S * context
                price += machine.WITHIN_S * width
                fixed = machine.FIXED_S + machine.BEFORE_S * context
                seconds = (fixed + rows * width * price) * machine.slower
                machine.now += seconds
                machine.calls.append((width, rows, seconds))

        class Timed(BatchGenerator):
            def _decode_step(self):
                step = super()._decode_step()
                machine.now += machine.STEP_S
                machine.steps.append(machine.now)
                return step

        kwargs = {"prefill_step_size": 10**9, "prompt_batch": TimedPrompts, **kwargs}
        return Timed(Cheap(), stop_tokens=[], **kwargs)


def read(gen, *uids):
    """Until each of `uids` has its first token."""
    left = set(uids)
    while left:
        left -= {r.uid for r in gen.next()[1]}


def test_a_prompt_alone_is_read_in_calls_of_a_second(monkeypatch):
    """The first is small, the second is not, and the pace stays known: the next
    prompt starts with a large one."""
    machine = Machine(monkeypatch)
    gen = machine.generator(prefill_pace=new_pace())
    read(gen, *gen.insert([long_prompt(30_000)], max_tokens=[1]))
    first, machine.calls = machine.calls, []
    read(gen, *gen.insert([long_prompt(8_000)], max_tokens=[1]))
    gen.close()
    widths = [width for width, *_ in first]
    assert widths[0] == 256 and widths[1] > 1024 and sum(widths) == 29_999
    assert max(seconds for *_, seconds in first) <= CALL_S * SLACK
    # Behind the start each is nearly as long as it may be, but for the last.
    assert min(seconds for *_, seconds in first[2:-1]) > 0.7 * CALL_S
    assert machine.calls[0][0] > 2048 and len(machine.calls) <= 3


def test_an_answer_never_waits_longer_than_half_a_second(monkeypatch):
    """Also for the first call beside it, with a pace from calls of a second."""
    machine = Machine(monkeypatch)
    gen = machine.generator(prefill_pace=new_pace(), decode_share=0.5)
    read(gen, *gen.insert([long_prompt(20_000)], max_tokens=[1]))
    machine.calls.clear()
    (answer,) = gen.insert([long_prompt(8)], max_tokens=[10_000])
    read(gen, answer)
    machine.steps.clear()
    read(gen, *gen.insert([long_prompt(30_000, 3)], max_tokens=[1]))
    gen.close()
    steps = machine.steps
    pauses = [b - a for a, b in zip(steps, steps[1:], strict=False)]
    assert max(pauses) <= PAUSE_S
    # And not much shorter than it may be: the prompt is read in large calls.
    assert sorted(pauses)[-5] > 0.7 * PAUSE_S


@pytest.mark.parametrize("prompts", [1, 2], ids=["it waits", "it comes in"])
def test_a_request_that_comes_during_a_large_call(prompts, monkeypatch):
    """It waits for the end of that call. While it is answered no call is longer than
    half a second. While it waits for a place they stay large: the prompt before it
    has to be read first, and small calls would only read that slower."""
    machine = Machine(monkeypatch)
    gen = machine.generator(prefill_pace=new_pace(), prefill_batch_size=prompts)
    gen.insert([long_prompt(40_000)], max_tokens=[1])
    while len(machine.calls) < 4:
        gen.next()
    assert machine.calls[-1][-1] > 0.7 * CALL_S
    machine.calls.clear()
    (late,) = gen.insert([long_prompt(100, 3)], max_tokens=[10_000])
    while gen._unprocessed_sequences:
        gen.next()
    if prompts == 2:
        read(gen, late)
        assert machine.calls[0][:2] == (99, 2)
        while gen._currently_processing:
            gen.next()
    gen.close()
    seconds = [seconds for *_, seconds in machine.calls]
    assert len(seconds) > 2
    if prompts == 2:
        assert max(seconds) <= PAUSE_S
    else:
        assert min(seconds[:-1]) > 0.7 * CALL_S


def test_prompts_read_together_share_the_call(monkeypatch):
    """The time is that of the call, however many rows are in it."""
    machine = Machine(monkeypatch)
    gen = machine.generator(prefill_pace=new_pace(), prefill_batch_size=2)
    prompts = [long_prompt(20_000, n) for n in range(2)]
    read(gen, *gen.insert(prompts, max_tokens=[1, 1]))
    gen.close()
    assert machine.calls[0][:2] == (128, 2)
    assert {rows for _, rows, _ in machine.calls} == {2}
    assert max(seconds for *_, seconds in machine.calls) <= CALL_S * SLACK
    assert max(width for width, *_ in machine.calls) > 1500


def test_a_long_context_from_the_prompt_cache_starts_small(monkeypatch):
    """A price from short prompts says too little about a call behind 100,000
    tokens, where a token takes twice as long. One call there says it."""
    machine = Machine(monkeypatch)
    gen = machine.generator(prefill_pace=new_pace())
    read(gen, *gen.insert([long_prompt(6_000)], max_tokens=[1]))
    machine.calls.clear()
    cache = [KVCache()]
    cache[0].update_and_fetch(*[mx.zeros((1, 1, 100_000, 1))] * 2)
    talk = long_prompt(100_000)
    rest = [long_prompt(9_000, 3)]
    read(gen, *gen.insert(rest, max_tokens=[1], caches=[cache], all_tokens=[talk]))
    gen.close()
    seconds = [seconds for *_, seconds in machine.calls]
    assert max(seconds) <= CALL_S * SLACK
    assert max(seconds[1:-1]) > 0.8 * CALL_S


def test_a_slow_machine_reads_small_calls_beside_others_only(monkeypatch):
    """Alone they are no narrower than those of a set slice, but for the first."""
    machine = Machine(monkeypatch, slower=40)
    gen = machine.generator(prefill_pace=new_pace(), decode_share=0)
    read(gen, *gen.insert([long_prompt(1_281)], max_tokens=[1]))
    assert [width for width, *_ in machine.calls] == [256, 512, 512]
    read(gen, *gen.insert([long_prompt(8)], max_tokens=[10_000]))
    machine.calls.clear()
    read(gen, *gen.insert([long_prompt(1_025)], max_tokens=[1]))
    gen.close()
    assert [width for width, *_ in machine.calls] == [256] * 4


@pytest.mark.parametrize("is_alone", [True, False])
def test_a_call_that_makes_itself_dearer_keeps_its_time(is_alone, monkeypatch):
    """GLM-4.7-Flash again, where the price doubles within the first calls: whoever
    comes or writes meanwhile waits about as long as with any other model."""
    machine = Machine(monkeypatch).as_glm()
    gen = machine.generator(prefill_pace=new_pace(), decode_share=0)
    if not is_alone:
        read(gen, *gen.insert([long_prompt(8)], max_tokens=[10_000]))
    read(gen, *gen.insert([long_prompt(12_000)], max_tokens=[1]))
    gen.close()
    longest = max(seconds for *_, seconds in machine.calls)
    assert longest <= (1.3 * CALL_S if is_alone else 1.1 * PAUSE_S)


@pytest.mark.parametrize("prompts", [1, 2])
def test_alone_no_prompt_is_read_slower_than_with_a_set_slice(prompts, monkeypatch):
    """With the times of GLM-4.7-Flash, whose calls unpack every key before them. Two
    prompts in one call are no slower either."""
    assert hasattr(core, "PrefillPace")  # the pace is the change
    taken = {}
    for way in ("auto", "set"):
        machine = Machine(monkeypatch).as_glm()
        sized = {"prefill_pace": new_pace()} if way == "auto" else {}
        gen = machine.generator(prefill_batch_size=prompts, **sized)
        texts = [long_prompt(60_000, n) for n in range(prompts)]
        read(gen, *gen.insert(texts, max_tokens=[1] * prompts))
        gen.close()
        taken[way] = sum(seconds for *_, seconds in machine.calls)
        # Whoever comes meanwhile waits no longer than for a set slice.
        taken[way, "longest"] = max(seconds for *_, seconds in machine.calls)
    assert taken["auto"] < taken["set"]
    assert taken["auto", "longest"] <= taken["set", "longest"] * SLACK


def test_what_a_short_call_takes_is_no_pace_of_a_large_one():
    """A short prompt and the rest of a long one have a high price for each token.
    One that takes less than what is known counts, and so does a large slow one."""
    pace = new_pace()
    pace.observe(30, 30, 0.056)
    assert pace.samples == 0 and pace.width(1, 0, True) == 256
    pace.observe(4096, 4096, 0.82)
    wide = pace.width(1, 4096, True)
    assert wide > 3000
    for tokens in (3, 30, 300):
        pace.observe(tokens, 5000, 0.05 + tokens * 2e-4)
    assert pace.samples == 1 and pace.width(1, 4096, True) == wide
    pace.observe(300, 5000, 300 * 1e-4)
    assert pace.seconds_per_token == pytest.approx(1e-4)
    pace.observe(4096, 4096, 4.1)
    assert pace.seconds_per_token == pytest.approx(1e-3, rel=0.01)


def test_calls_that_are_kept_narrow_show_that_the_machine_got_slower(monkeypatch):
    """A limit holds them below what the time allows, and a call within the time
    stays as it is. Once they take longer than an answer may wait they shrink."""
    machine = Machine(monkeypatch)
    machine.TOKEN_S = 5e-5
    gen = machine.generator(prefill_pace=new_pace(), prefill_step_size=2048)
    read(gen, *gen.insert([long_prompt(8)], max_tokens=[10_000]))
    machine.calls.clear()
    read(gen, *gen.insert([long_prompt(12_000)], max_tokens=[1]))
    assert [width for width, *_ in machine.calls[2:6]] == [2048] * 4
    machine.calls.clear()
    machine.slower = 4
    read(gen, *gen.insert([long_prompt(12_000, 3)], max_tokens=[1]))
    gen.close()
    first, second, *others = [seconds for *_, seconds in machine.calls]
    assert first > second and first > PAUSE_S >= max(others)


def test_a_width_lies_on_the_grid_of_the_valve():
    pace = new_pace(1 / 3000)
    for rows in (1, 2, 3, 8):
        for is_alone in (True, False):
            width = pace.width(rows, 0, is_alone)
            in_time = width * rows <= 3000 * (1 if is_alone else 0.5)
            least = 512 if is_alone else 256
            assert width % 64 == 0 and width >= least and (in_time or width == least)
    # So many rows that the first call has no 64 tokens for each.
    assert new_pace().width(8, 0, True) == 64


def test_memory_cuts_what_the_time_allows(monkeypatch):
    """The valve has the last word, and its narrow calls do not slow the pace: with
    room again the next call is a large one."""

    class Narrow(Told):
        most_tokens = 640

        def width(self, wanted):
            return min(wanted, self.most_tokens)

    machine, valve = Machine(monkeypatch), Narrow()
    gen = machine.generator(prefill_pace=new_pace(), prefill_valve=valve)
    read(gen, *gen.insert([long_prompt(6_000)], max_tokens=[1]))
    valve.most_tokens = 10**9
    machine.calls.clear()
    read(gen, *gen.insert([long_prompt(9_000)], max_tokens=[1]))
    valve.most_tokens = 640
    narrow = len(machine.calls)
    read(gen, *gen.insert([long_prompt(9_000)], max_tokens=[1]))
    valve.most_tokens = 10**9
    wide = len(machine.calls)
    read(gen, *gen.insert([long_prompt(9_000)], max_tokens=[1]))
    gen.close()
    widths = [width for width, *_ in machine.calls]
    assert max(widths[narrow:wide]) == 640
    assert widths[wide] > 2048


def test_the_rest_of_a_prompt_behind_a_long_context_is_no_pace():
    """It is dearer than what was measured, and cheaper than what is assumed so far
    behind it: a call as large as the smallest one says what a token costs there."""
    pace = new_pace()
    pace.observe(4096, 4096, 0.82)
    pace.observe(64, 100_064, 0.0755)
    assert pace.samples == 1 and pace.context == 4096
    pace.observe(256, 100_256, 0.15)
    assert pace.samples == 2 and pace.context == 100_256


def test_a_queue_is_read_no_slower_than_with_a_set_slice(monkeypatch):
    """Four long prompts, two at a time, with the times of GLM-4.7-Flash."""
    taken = {}
    for way in ("auto", "set"):
        machine = Machine(monkeypatch).as_glm()
        sized = {"prefill_pace": new_pace()} if way == "auto" else {}
        gen = machine.generator(prefill_batch_size=2, **sized)
        texts = [long_prompt(40_000, n) for n in range(4)]
        read(gen, *gen.insert(texts, max_tokens=[1] * 4))
        gen.close()
        taken[way] = sum(seconds for *_, seconds in machine.calls)
    assert taken["auto"] < taken["set"]


@pytest.mark.parametrize(
    ("measured", "reason"),
    [
        (1, "memory has no room for more"),
        (0, "memory has no room for more, by the guess of the warm-up"),
    ],
)
@pytest.mark.parametrize("prompts", [1, 2])
def test_health_names_the_reason_where_the_valve_cuts(prompts, measured, reason):
    """What the last call read of each prompt, not the size the time allows. Before a
    call is measured the valve goes by a guess, and there can be room for more."""

    class Narrow(Told):
        samples = measured

        def width(self, wanted):
            return min(wanted, 640)

        def describe(self):
            return {}

    told = []
    with by_time(wide_llama(), 1e-4, prompt_concurrency=2) as engine:
        valve = Narrow()
        valve.begin = lambda n: told.append(engine.health()["prefill_call"])
        engine.prefill_valve = engine._gen.prefill_valve = valve
        requests = [
            GenerationRequest(long_prompt(3000, n), max_tokens=2)
            for n in range(prompts)
        ]
        for stream in submit_together(engine, requests):
            collect(stream)
    assert told[1] == {
        "tokens": 640 // prompts,
        "rows": prompts,
        "reason": reason,
    }
    assert told[-1]["reason"] == "the prompt has no more up to its next boundary"


def test_the_first_call_after_a_start_names_the_valve_that_cuts_it():
    """No call has been timed then either, and the pace says so where nothing cuts. By
    the guess there is room for 128 tokens; those behind the first call have all."""
    with Engine(wide_llama(), prefill_slice="auto") as engine:
        reasons, widths = reasons_of(engine), calls_of(engine)
        valve = engine.prefill_valve
        # What a warm-up tells depends on the machine, and can be nothing.
        valve.bytes_per_token, valve._is_guess = MIB, True
        valve._held = lambda: 0
        valve.ceiling = valve._ceiling = lambda anew=False: (
            None if widths else 140 * MIB
        )
        collect(engine.submit(GenerationRequest(long_prompt(1000), max_tokens=2)))
    assert widths[0] == 128
    assert reasons[0] == "memory has no room for more, by the guess of the warm-up"


def test_the_estimate_of_the_valve_holds_for_narrow_and_wide_calls():
    """Every call takes 300 MiB and half a MiB a token, as the calls of a real model
    do. After wide calls a narrower one is not taken for as cheap a token, and after
    a few calls it is not cut to far less than what has room."""

    def takes(tokens):
        return 300 * MIB + tokens * MIB // 2

    for room in (2000, 1500, 1000, 700):
        mem = Memory(active=20 * GIB, free=900 * GIB, recommended=0)
        valve = mem.valve()
        for tokens in (256, 4096, 4096, 4096, 4096):
            mem.call(valve, tokens, takes(tokens))
            valve.context += tokens
        assert valve.takes(4096) == pytest.approx(takes(4096), rel=0.5)
        mem.free, widths = room * MIB, []
        for _ in range(12):
            widths.append(width := valve.width(4096))
            assert takes(width) <= room * MIB
            valve.begin(width)
            mem.peak = mem.active + takes(width)
            valve.observe(width)
            valve.context += width
        assert sum(widths[4:]) / 8 >= 0.45 * (room - 300) * 2


def test_wide_calls_come_back_after_they_took_much():
    """Behind a long context they took 8 GiB each. For the next prompt they take
    less, and the estimate follows from the calls that have room."""
    mem = Memory(active=20 * GIB, free=900 * GIB, recommended=0)
    valve = mem.valve()
    mem.call(valve, 256, 428 * MIB)
    for _ in range(4):
        mem.call(valve, 4096, 8 * GIB)
    mem.free, widths = 5 * GIB, []
    for _ in range(8):
        widths.append(width := valve.width(4096))
        valve.begin(width)
        mem.peak = mem.active + 300 * MIB + width * MIB // 2
        valve.observe(width)
        valve.context += width
    assert widths[0] < 4096 and widths == sorted(widths) and widths[-1] == 4096


def test_short_newcomers_do_not_hold_back_a_long_prompt(monkeypatch):
    """One new short prompt a round. The long one has less to go than the time
    allows for a call, and still counts as going short."""
    machine = Machine(monkeypatch)
    pace = new_pace(2e-4)
    gen = machine.generator(prefill_pace=pace, prefill_batch_size=2, decode_share=0)
    (long_,) = gen.insert([long_prompt(3_000)], max_tokens=[1])
    assert pace.width(1, 0, True) > 3_000
    for n in range(60):
        gen.insert([long_prompt(8, n)], max_tokens=[1])
        if any(r.uid == long_ for r in gen.next()[1]):
            break
    guarded = gen.starved_calls
    gen.close()
    assert n < 40 and guarded > 0
    # That call keeps others out, so it is no longer than beside an answer.
    assert max(seconds for *_, seconds in machine.calls) <= PAUSE_S


def test_a_limit_for_the_call_holds_beside_the_pace(monkeypatch):
    machine = Machine(monkeypatch)
    gen = machine.generator(prefill_pace=new_pace(), prefill_step_size=1000)
    read(gen, *gen.insert([long_prompt(5_000)], max_tokens=[1]))
    gen.close()
    assert [width for width, *_ in machine.calls] == [256, 1000, 1000, 1000, 1000, 743]


def test_health_and_the_log_name_the_limit_that_is_set(caplog):
    """One that holds calls below what the time allows, and no other."""
    with by_time(wide_llama(), 1e-4, prefill_step_size=2048) as engine:
        widths, reasons = calls_of(engine), reasons_of(engine)
        collect(engine.submit(GenerationRequest(long_prompt(5000), max_tokens=2)))
        told = engine.health()
    assert widths == [2048, 2048, 903]
    assert told["batching"]["prefill_step_size"] == 2048
    assert reasons[:2] == ["--prefill-step-size is the limit"] * 2
    pace = core.PrefillPace(most=2048)
    with caplog.at_level("INFO"):
        for tokens, context in ((256, 256), (2048, 2304), (2048, 4352)):
            pace.observe(tokens, context, tokens / 3000)
    (line,) = [r.getMessage() for r in caplog.records]
    assert line == (
        "prefill: 3000 tokens per second; the next call of one prompt reads 2048 tokens "
        "alone, and 1152 beside an answer"
    )


@pytest.mark.parametrize("slower", [0.01, 40])
def test_a_set_slice_does_not_follow_the_time(slower, monkeypatch):
    machine = Machine(monkeypatch, slower)
    gen = machine.generator(prefill_slice=512)
    read(gen, *gen.insert([long_prompt(2_049)], max_tokens=[1]))
    gen.close()
    assert [width for width, *_ in machine.calls] == [512] * 4


def test_a_call_that_copies_caches_is_no_pace(monkeypatch):
    """The first call of rows that joined copies the caches of both."""
    machine, pace = Machine(monkeypatch), new_pace()
    told, observe = [], pace.observe
    pace.observe = lambda tokens, *rest: told.append(tokens) or observe(tokens, *rest)
    gen = machine.generator(prefill_pace=pace, prefill_batch_size=2)
    (long_,) = gen.insert([long_prompt(30_000)], max_tokens=[1])
    while len(machine.calls) < 3:
        gen.next()
    gen.insert([long_prompt(700, 3)], max_tokens=[1])
    read(gen, long_)
    gen.close()
    joined = [width * rows for width, rows, _ in machine.calls if rows == 2]
    assert joined and joined[0] not in told
    assert len(told) >= len(machine.calls) - 2


def hybrid():
    """The tiny hybrid, for prompts of more than 512 tokens."""
    mx.random.seed(0)
    args = {**TINY_HYBRID, "max_position_embeddings": 4096}
    model = qwen3_next.Model(qwen3_next.ModelArgs(**args))
    mx.eval(model.parameters())
    return model


def qwen35():
    """The tiny Qwen3.5 with a trunk for a draft head, for as long a prompt."""
    mx.random.seed(0)
    text = {**TINY_QWEN35_WRAPPED["text_config"], "max_position_embeddings": 4096}
    args = {**TINY_QWEN35_WRAPPED, "text_config": text}
    model = qwen3_5.Model(qwen3_5.ModelArgs.from_dict(args))
    mx.eval(model.parameters())
    return model


def by_time(model, seconds_per_token=None, **kwargs):
    """An engine whose calls have the size of this price, whatever they take."""
    assert hasattr(core, "PrefillPace")  # the pace is the change
    engine = Engine(model, prefill_slice="auto", **kwargs)
    hold(engine.prefill_pace, seconds_per_token)
    return engine


def calls_of(engine):
    """The tokens of every prefill call from here on."""
    widths, begin = [], engine.prefill_valve.begin
    engine.prefill_valve.begin = lambda n: widths.append(n) or begin(n)
    return widths


def reasons_of(engine):
    """What /health gives as the reason of each prefill call, as it runs."""
    assert "prefill_call" in engine.health()
    reasons, begin = [], engine.prefill_valve.begin
    engine.prefill_valve.begin = lambda n: (
        reasons.append(engine.health()["prefill_call"]["reason"]) or begin(n)
    )
    return reasons


@pytest.mark.parametrize("model", [wide_llama, hybrid, gemma_with_blocks])
def test_the_answer_is_that_of_a_set_slice(model):
    """Also where a call is far wider than the sliding window of the model."""
    model, prompt = model(), long_prompt(1500)
    with Engine(model, prefill_slice=512) as engine:
        want = collect(engine.submit(GenerationRequest(prompt, max_tokens=8)))
        health = engine.health()
        assert "prefill_pace" in health and health["prefill_pace"] is None
        assert health["prefill_call"]["rows"] == 1
    with by_time(model, 1e-3) as engine:
        got = collect(engine.submit(GenerationRequest(prompt, max_tokens=8)))
    assert got == want


def test_health_names_the_size_of_the_calls():
    assert hasattr(core, "PrefillPace")  # the pace is the change
    with Engine(wide_llama(), prefill_slice="auto") as engine:
        told = engine.health()
        assert told["batching"]["prefill_slice"] == "auto"
        assert told["batching"]["prefill_step_size"] is None
        assert told["prefill_pace"]["tokens_per_second"] is None
        assert told["prefill_pace"]["seconds"] == {"alone": 1.0, "beside": 0.45}
        reasons = reasons_of(engine)
        list(engine.submit(GenerationRequest(long_prompt(300), max_tokens=2)))
        told = engine.health()
    assert reasons == ["no call has been measured yet", told["prefill_call"]["reason"]]
    assert told["prefill_call"]["tokens"] == 43
    told = told["prefill_pace"]
    assert told["samples"] > 0 and told["tokens_per_second"] > 0


def test_a_set_slice_and_its_limit_hold_together_and_health_names_the_smaller():
    """Both were set: a call reads no more than either says."""
    for flags, reason in (
        ({"prefill_slice": 512, "prefill_step_size": 256}, "--prefill-step-size"),
        ({"prefill_slice": 256}, "--prefill-slice"),
    ):
        with Engine(wide_llama(), **flags) as engine:
            widths, reasons = calls_of(engine), reasons_of(engine)
            collect(engine.submit(GenerationRequest(long_prompt(600), max_tokens=2)))
        assert widths == [256, 256, 87]
        assert reasons[0] == f"{reason} is the limit"


def test_the_reason_of_a_slow_machine_is_the_smallest_call():
    pace = new_pace(0.01)
    assert [pace.width(1, 0, is_alone) for is_alone in (True, False)] == [512, 256]
    assert pace.reason == "no call is planned smaller"


@pytest.mark.parametrize("step_size", [None, 3])
def test_the_warm_up_is_no_call_of_a_prompt(step_size):
    """It is cold and reads 3 tokens, as many as any call with that limit."""
    assert hasattr(core, "PrefillPace")  # the pace is the change
    with Engine(
        wide_llama(), prefill_slice="auto", prefill_step_size=step_size
    ) as engine:
        told = engine.health()
        assert "prefill_call" in told and told["prefill_call"] is None
        assert told["prefill_pace"]["samples"] == 0
        collect(engine.submit(GenerationRequest(long_prompt(80), max_tokens=2)))
        assert engine.health()["prefill_pace"]["samples"] > 0


def test_calls_that_a_limit_keeps_narrow_give_a_price():
    """With `--prefill-step-size 64` no call is wider, whatever a token costs."""
    assert hasattr(core, "PrefillPace")  # the pace is the change
    pace = core.PrefillPace(most=64)
    pace.observe(8, 8, 0.1)  # the warm-up says nothing
    assert pace.samples == 0
    for context in (64, 128, 192):
        pace.observe(64, context, 0.064)
    assert pace.samples == 3 and pace.describe()["tokens_per_second"] == 1000


def test_an_image_block_stays_whole_in_calls_sized_by_time():
    """It is longer than the first call may be; the engine refuses a cut one."""
    model, spans = gemma_with_blocks(), [block(100, 500)]
    request = GenerationRequest(prompt_of(900), max_tokens=6, spans=spans)
    with Engine(model, prefill_slice=1024) as engine:
        want = collect(engine.submit(request))
    with by_time(model) as engine:
        widths = calls_of(engine)
        assert collect(engine.submit(request)) == want
    assert widths == [100, 400, 256, 143]


def test_the_draft_head_gets_the_prompt_of_calls_of_any_size(tmp_path):
    """Its history holds a pair for each token of the prompt, over the ends of the
    calls too, and the answer it drafts for is the plain one."""
    assert hasattr(core, "PrefillPace")  # the pace is the change
    model, prompt = qwen35(), long_prompt(1500)
    truth = plain_transcript(model, prompt, 12)
    engine, proposer = head_engine(tmp_path, model, prefill_slice="auto")
    hold(engine.prefill_pace, None)
    with engine:
        engine.speculator.regulator.fixed = 2
        primed = proposer.describe()["primed_pairs"]
        cycles = engine.speculator.describe()["cycles"]
        widths, begin = calls_of(engine), engine.prefill_valve.begin

        def larger_from_the_third_on(tokens):
            begin(tokens)
            if len(widths) == 2:
                pace = engine.prefill_pace
                pace.seconds_per_token, pace.context = 1e-3, sum(widths)

        engine.prefill_valve.begin = larger_from_the_third_on
        out = collect(engine.submit(GenerationRequest(prompt, max_tokens=12)))
        assert_plain(engine, out, truth)
        assert proposer.describe()["primed_pairs"] - primed == len(prompt) - 2
        assert engine.speculator.describe()["cycles"] > cycles
    assert widths == [256, 256, 896, 91]


@pytest.mark.parametrize("layout", LAYOUTS)
def test_the_table_on_disk_gives_calls_of_any_size_their_rows(layout, tmp_path):
    """The rows of a large call come from the files as those of a small one do: the
    answer is that of the table in memory, read in the same calls."""
    folder = write_checkpoint(tmp_path / "checkpoint", layout)
    resident, _ = utils.load_model(folder)
    model, stream = streamed(folder)
    prompt, answers = long_prompt(1500), []
    for each, parts in ((resident, None), (model, {"ngram_table": stream})):
        with by_time(each, 1e-3, streamed=parts) as engine:
            widths = calls_of(engine)
            request = GenerationRequest(prompt, max_tokens=6)
            answers.append(collect(engine.submit(request)))
            assert widths == [896, 603]
            health = engine.health()["streamed"]
    assert answers[0] == answers[1]
    table = health["ngram_table"]
    assert table["read_errors"] == 0 and table["rows_asked"] >= len(prompt)


def test_each_call_wider_than_the_stride_leaves_a_checkpoint():
    """An edit deep in a prompt resumes from the end of the last call before it."""
    prompt = long_prompt(1000)
    with by_time(hybrid(), checkpoint_stride=64) as engine:
        list(engine.submit(GenerationRequest(prompt, max_tokens=2)))
        edited = [*prompt[:600], *long_prompt(50, 9)]
        stream = engine.submit(GenerationRequest(edited, max_tokens=2))
        list(stream)
    assert stream.prompt_cached == 512


@pytest.mark.parametrize(
    "flags, slice_, step",
    [([], "auto", None), (["--prefill-slice", "512"], 512, None)],
)
def test_the_server_sizes_the_calls_by_time_unless_a_number_is_set(flags, slice_, step):
    args = serve_args(*flags)
    assert (args.prefill_slice, args.prefill_step_size) == (slice_, step)


@pytest.mark.parametrize("value", ["0", "-1", "fast", ""])
def test_a_slice_is_auto_or_a_number_above_zero(value, capsys):
    with pytest.raises(SystemExit):
        serve_args("--prefill-slice", value)
    assert "--prefill-slice" in capsys.readouterr().err


@pytest.mark.parametrize("slice_, widths", [(3000, [3000, 999]), (2048, [2048, 1951])])
def test_a_set_slice_is_the_size_of_the_calls(slice_, widths):
    """Also above 2048, the limit of a call where none is set."""
    with Engine(wide_llama(), prefill_slice=slice_) as engine:
        ran = calls_of(engine)
        collect(engine.submit(GenerationRequest(long_prompt(4000), max_tokens=2)))
        limit = engine.health()["batching"]["prefill_step_size"]
    assert ran == widths and limit == max(slice_, 2048)

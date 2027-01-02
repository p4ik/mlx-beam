"""The limit for the memory of the whole process: what counts, what goes first, and
what a run with more load than fits takes at the most."""

import contextlib
import gc
import itertools
import json
import mmap
import subprocess
import sys
import threading
import time
from bisect import bisect_right
from collections import deque
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import pytest
from mlx.utils import tree_flatten

from mlx_beam import modalities
from mlx_beam._vendor.mlx_lm.generate import (
    BatchGenerator,
    _growth,
    _takes_in_one_go,
)
from mlx_beam._vendor.mlx_lm.models import gemma4_text
from mlx_beam._vendor.mlx_lm.models.cache import (
    ArraysCache,
    BatchRotatingKVCache,
)
from mlx_beam.api.metrics import render
from mlx_beam.engine import (
    ContextTooLong,
    Engine,
    EngineDead,
    GenerationRequest,
    KVPolicy,
    memory,
    persist,
)
from mlx_beam.engine.kv import make_request_cache
from mlx_beam.engine.lookup import LookupProposer
from mlx_beam.engine.memory import (
    RELEASE_WAIT_S,
    SETTLED_WINDOW_S,
    LimitTooLow,
    MemoryLimit,
    ProcessMemory,
    highest_since_last,
    process_memory,
    take_new_buffer,
)
from mlx_beam.engine.prefix import HEAD
from mlx_beam.engine.proposer import load_bundled_head
from mlx_beam.engine.request import SamplingParams
from mlx_beam.engine.valve import PEAK, PeakMemory, PrefillValve, _Call
from mlx_beam.server import BeamServer, Served
from tests.stub_tokenizer import StubTokenizer
from tests.test_engine import (
    GEMMA4_SHARED,
    IDENTITY,
    _tiny,
    tiny_hybrid,
    wait_for_an_entry,
)
from tests.test_quantized_kv import TINY_LLAMA, tiny_llama
from tests.test_qwen4_moe import MOE
from tests.test_qwen4_moe import tiny as tiny_qwen4
from tests.test_server import call, sse_payloads
from tests.test_speculative import head_engine, tiny_qwen35
from tests.test_valve import Told as NoLimit
from tests.test_valve import long_prompt, wide_llama
from tests.test_vision_core import block, gemma_with_blocks, outcome, prompt_of

GIB, MIB = 2**30, 2**20


class Mac:
    """The memory of a process as macOS and MLX tell it. `late` was given back by
    MLX and is still charged for: it goes at the next quarter of a second, or step by
    step from the moment on when the GPU gets a new buffer."""

    def __init__(self, active=0, pool=0, python=0, driver=0):
        self.active, self.pool, self.python = active, pool, python
        self.driver, self.late = driver, 0
        self.now, self.told, self.peak = 0.0, [], 0
        self.takes_back, self.most = False, 0

    def process(self):
        graphics = self.active + self.pool + self.driver + self.late
        self.peak = max(self.peak, graphics + self.python)
        self.most = max(self.most, graphics + self.python)
        return ProcessMemory(graphics + self.python, self.peak, graphics)

    def give_back(self):
        self.late, self.pool = self.late + self.pool, 0

    def tell(self, value):
        self.told.append(value)
        return 90 * GIB

    def highest(self):
        """The most since the last call; what is charged for now is in the next too."""
        self.process()
        most, self.most = self.most, 0
        self.process()
        return most

    def take_new(self):
        self.takes_back = True

    def sleep(self, seconds):
        is_due = self.now // 0.25 < (self.now + seconds) // 0.25
        self.now += seconds
        if is_due:
            self.late = 0
        elif self.takes_back:
            self.late = max(0, self.late - 100 * MIB)

    def limit(self, limit, peak=None, has_highest=False):
        return MemoryLimit(
            limit,
            process=self.process,
            active=lambda: self.active,
            pool=lambda: self.pool,
            give_back=self.give_back,
            set_mlx_limit=self.tell,
            peak=peak or PeakMemory(),
            clock=lambda: self.now,
            sleep=self.sleep,
            take_new=self.take_new,
            highest=self.highest if has_highest else lambda: None,
        )


def at_rest():
    """What the process holds once nothing goes any more of what others gave back: that
    takes up to 0.3 s."""
    gc.collect()
    mx.synchronize()
    mx.clear_cache()
    held, alike = process_memory(), 0
    while alike < 8:
        time.sleep(0.05)
        before, held = held, process_memory()
        alike = alike + 1 if abs(held.used - before.used) < MIB else 0
    return held


def test_the_system_charges_for_mlx_and_for_what_python_holds():
    """The counter of the whole process, and the part of it that is MLX's."""
    # The first work on the GPU also brings what the driver holds for itself.
    mx.eval(mx.ones((64, 64), mx.uint8))
    before = at_rest()
    array = mx.ones((64, MIB), mx.uint8)
    mx.eval(array)
    # Pages of its own: the heap can have some that are counted already.
    held, page = mmap.mmap(-1, 32 * MIB), b"x" * mmap.PAGESIZE
    for _ in range(len(held) // len(page)):
        held.write(page)
    after = process_memory()
    assert after.used - before.used == pytest.approx(96 * MIB, abs=8 * MIB)
    assert after.peak >= after.used
    if sys.platform == "darwin":
        assert after.graphics - before.graphics >= 60 * MIB
    del array, held


def test_mlx_may_hold_what_the_rest_of_the_process_leaves():
    """The driver has memory of its own; what MLX gave back is not the rest."""
    mac = Mac(active=5 * GIB, pool=GIB, python=GIB // 2, driver=GIB // 2)
    limit = mac.limit(10 * GIB)
    assert limit.rest() == GIB and limit.used() == 6 * GIB
    assert limit.hold() == 9 * GIB == mac.told[-1]
    mac.give_back()
    assert limit.rest() == GIB
    # Told again only when it changes: Python took more.
    told = len(mac.told)
    limit.hold()
    assert len(mac.told) == told
    mac.python += GIB
    limit.hold()
    assert mac.told[-1] == 8 * GIB
    # What is still charged for after the window was never on its way back.
    mac.now += SETTLED_WINDOW_S + 1
    assert limit.rest() == 3 * GIB
    limit.release()
    assert mac.told[-1] == 90 * GIB


def test_a_system_without_a_reading_for_the_gpu_counts_mlx_once():
    """Linux says what the process has in all, the buffers of MLX included."""
    mac = Mac(active=5 * GIB, pool=GIB, python=GIB)
    limit = mac.limit(10 * GIB)
    limit._process = lambda: mac.process()._replace(graphics=None)
    assert limit.rest() == GIB and limit.used() == 6 * GIB
    assert limit.hold() == 9 * GIB
    limit.model_is_loaded()
    assert limit.reserve == int(4 * GIB / 10)
    limit.make_way(20 * GIB)
    assert limit.waited_s == 0


def test_a_limit_above_the_one_of_mlx_leaves_mlx_its_own():
    mac = Mac()
    mac.limit(200 * GIB).hold()
    assert max(mac.told) == mac.told[-1] == 90 * GIB


def test_kept_buffers_go_back_when_the_rest_takes_their_room():
    mac = Mac(active=5 * GIB, pool=2 * GIB)
    limit = mac.limit(8 * GIB)
    limit.hold()
    assert mac.pool == 2 * GIB
    mac.python = 2 * GIB
    limit.hold()
    assert mac.pool == 0


def test_work_waits_until_the_system_took_back_what_it_needs():
    """MLX gave 1 GiB back that macOS still charges for: work that has room beside it
    does not wait, other work does, and is told how long."""
    mac = Mac(active=5 * GIB, pool=GIB)
    limit = mac.limit(7 * GIB)
    limit.rest()
    mac.give_back()
    limit.make_way(500 * MIB)
    assert limit.waited_s == 0
    limit.make_way(1500 * MIB)
    assert mac.late <= 600 * MIB and 0 < limit.waited_s < 0.1
    # Nothing on its way back: there is nothing to wait for.
    mac.late, waited = 0, limit.waited_s
    limit.rest()
    limit.make_way(9 * GIB)
    assert limit.waited_s == waited


ON_THE_GPU = pytest.mark.skipif(
    mx.default_device() != mx.gpu or not mx.metal.is_available(),
    reason="only the driver of the GPU takes buffers back late",
)


@ON_THE_GPU
def test_macos_takes_back_soon_what_work_waits_for():
    """Left alone it does so four times a second: of five waits each would begin right
    after one of these moments."""
    before = mx.set_wired_limit(mx.device_info()["max_recommended_working_set_size"])
    waited = []
    try:
        for _ in range(5):
            buffers = [mx.ones((32, MIB), mx.uint8) for _ in range(16)]
            mx.eval(buffers)
            mx.synchronize()
            limit = MemoryLimit(process_memory().used)
            limit.rest()
            del buffers
            mx.clear_cache()
            limit.make_way(400 * MIB)
            assert process_memory().used + 400 * MIB <= limit.limit
            waited.append(limit.waited_s)
    finally:
        mx.set_wired_limit(before)
    assert sum(waited) < 0.5


@ON_THE_GPU
def test_a_buffer_that_mlx_keeps_is_not_taken_for_a_new_one():
    """One the GPU had before does not make macOS take anything back."""
    mx.clear_cache()
    for _ in range(3):
        kept, held = mx.get_cache_memory(), mx.get_active_memory()
        take_new_buffer()
        assert mx.get_cache_memory() > kept and mx.get_active_memory() == held


def test_what_the_driver_holds_is_what_most_readings_show():
    """A reading right after MLX gave 2 GiB back shows them too, one right after it
    took 2 GiB, not written yet, shows none of the driver's."""
    mac = Mac(active=5 * GIB, python=GIB, driver=200 * MIB)
    limit, process = mac.limit(20 * GIB), mac.process
    late, unwritten = 2 * GIB, -2 * GIB
    for off in (0, 0, late, 0, unwritten, 0, 0, late, 0, 0):
        mac.now += 0.1
        limit._process = lambda off=off: ProcessMemory(
            process().used + off, 0, process().graphics + off
        )
        limit.rest()
    assert limit.rest() == GIB + 200 * MIB


def test_what_never_goes_back_is_waited_for_once():
    """The driver takes memory of its own once there is work. It looks like buffers on
    their way back, until none of it goes."""
    mac = Mac(active=5 * GIB)
    limit = mac.limit(6 * GIB)
    limit.rest()
    mac.driver = GIB // 2
    mac.sleep = lambda seconds: setattr(mac, "now", mac.now + seconds)
    limit._sleep = mac.sleep
    limit.make_way(GIB)
    assert RELEASE_WAIT_S <= limit.waited_s < 1.1 * RELEASE_WAIT_S
    assert limit.rest() == GIB // 2
    waited = limit.waited_s
    limit.make_way(GIB)
    assert limit.waited_s == waited


class Stuck(Mac):
    """`late` does not go before `until`, whatever the GPU gets."""

    until = 0.0

    def process(self):
        self.late = self.late if self.now < self.until else 0
        return super().process()

    def sleep(self, seconds):
        self.now += seconds


@pytest.fixture(params=[100, 200, 300])
def stuck(request):
    """A limit that knows the driver's own, and how much is late from now on for 1 s."""
    mac = Stuck(active=33 * GIB, python=400 * MIB, driver=200 * MIB)
    limit = mac.limit(34 * GIB + 300 * MIB)
    limit.model_is_loaded()
    for _ in range(60):
        mac.now += 0.1
        limit.hold()
    mac.late, mac.until = request.param * MIB, mac.now + 1
    return mac, limit


@pytest.mark.parametrize("ask", ["opens", "admits"])
def test_a_step_does_not_run_beside_what_macos_does_not_take_back(stuck, ask, caplog):
    """It had room without that. The wait ends, and then it has none."""
    mac, limit = stuck
    needs, ran = limit.left() - 20 * MIB, []
    while mac.now < mac.until + 1:
        args = (needs, 1) if ask == "opens" else (needs,)
        if getattr(limit, ask)(*args):
            ran.append(mac.now)
            assert mac.process().used + needs <= limit.limit
        mac.now += 0.05
    assert ran and ran[0] >= mac.until
    assert caplog.text.count("still counts") == 1


def test_a_wait_in_vain_for_next_to_nothing_is_not_told(caplog):
    mac = Stuck(active=33 * GIB, python=400 * MIB, driver=200 * MIB)
    limit = mac.limit(34 * GIB)
    limit.model_is_loaded()
    mac.now, mac.late, mac.until = 1.0, 2 * MIB, 99
    assert not limit.make_way(GIB) and limit.waited_s > RELEASE_WAIT_S
    assert not caplog.text


def test_a_prefill_call_does_not_run_beside_what_macos_does_not_take_back(stuck):
    mac, limit = stuck
    peak, takes, ran = [0], 150 * MIB, []
    mac.active += 460 * MIB
    valve = PrefillValve(
        active=lambda: mac.active,
        peak=lambda: peak[0],
        begin_peak=lambda: None,
        pool=lambda: 0,
        free=lambda: 900 * GIB,
        recommended=0,
        clock=lambda: mac.now,
        limit=limit.for_prompts,
        make_way=limit.make_way,
    )
    valve.context = 1000
    valve.begin(64)
    peak[0] = mac.active + takes
    valve.observe(64)
    while mac.now < mac.until + 1:
        if valve.width(64) and valve.has_way(64):
            assert mac.process().used + takes <= limit.limit
            ran.append(mac.now)
        mac.now += 0.05
    assert ran and ran[0] >= mac.until


def test_a_call_that_has_to_wait_after_all_takes_nothing_of_its_prompt():
    """The round stalls, and the next one begins where it was."""
    request, model = GenerationRequest(long_prompt(300), max_tokens=5), wide_llama()
    with Engine(model, prefill_slice=64) as engine:
        want = [e.token for e in engine.submit(request)]
    with Engine(model, memory_limit=Told(), prefill_slice=64) as engine:
        turns, has_way = itertools.count(), engine.prefill_valve.has_way
        engine.prefill_valve.has_way = lambda n: next(turns) % 3 == 2 and has_way(n)
        assert [e.token for e in engine.submit(request)] == want
        stalled = engine.health()["prefill_valve"]["stalled_rounds"]
    assert stalled >= 8 and next(turns) > 12


def test_a_copy_too_waits_for_what_macos_takes_back_a_moment_later():
    """The pool goes for it, and MLX would take the new buffers beside the old."""
    mac = Mac(active=5 * GIB, pool=2 * GIB)
    limit = mac.limit(8 * GIB)
    limit.rest()
    valve = PrefillValve(
        active=lambda: mac.active,
        pool=lambda: mac.pool,
        give_back=mac.give_back,
        free=lambda: 90 * GIB,
        recommended=0,
        limit=limit.for_prompts,
        make_way=limit.make_way,
    )
    assert valve.make_room([GIB, GIB, 2 * GIB]) == 2
    assert mac.pool == 0 and 0 < mac.late <= GIB


@pytest.mark.parametrize("sizes, most", [([5] * 8, 80), ([5] * 40, 120), ([], 0)])
def test_of_many_layers_only_some_are_copied_at_once(sizes, most):
    """The GPU is done with the first before the last are sent off: for 40 layers it is
    not twice their size that needs room."""
    assert _takes_in_one_go(sizes) == most


def test_rows_that_come_are_copied_in_the_step_where_that_has_room():
    """40 layers of 1 MiB take no more than 24 of them at once, and there is room for
    30 MiB: nothing is copied before the step. 12 layers of 2 MiB may take 48."""

    class Room(NoLimit):
        def make_room(self, sizes):
            return bisect_right(list(itertools.accumulate(sizes)), 30 * MIB)

    gen = BatchGenerator(tiny_llama(), prefill_valve=Room())
    gen.decode_gate = Told()
    copied = []
    gen._copy_layers = lambda *args: copied.append(len(args[0]))
    for layers, size in ((40, MIB), (12, 2 * MIB)):
        caches = [ArraysCache(1) for _ in range(layers)]
        for cache in caches:
            cache[0] = mx.zeros((4, size // 16))
        gen._generation_batch.prompt_cache = caches
        gen.settle()
    assert copied == [12]
    gen._generation_batch.prompt_cache = []
    gen.close()


@pytest.mark.parametrize("is_hard, factors", [(False, (1, 1)), (True, (16, 3))])
def test_a_hard_limit_counts_what_lies_there_while_layers_are_copied(is_hard, factors):
    """The padded rows beside the joined ones: all layers in one go, then a layer."""

    class Full(NoLimit):
        is_full = False

        def make_room(self, sizes):
            asked.append(sizes)
            return 0 if self.is_full else len(sizes)

    asked, valve = [], Full()
    gen = BatchGenerator(
        wide_llama(), prefill_valve=valve, prefill_slice=64, prefill_batch_size=2
    )
    if is_hard:
        gen.decode_gate = Told()
    gen.insert([long_prompt(600)], max_tokens=[2])
    for _ in range(3):
        gen.next()
    gen.insert([long_prompt(200, 3)], max_tokens=[2])
    valve.is_full = True
    gen.next()
    (_, size), *_ = gen._apart
    gen.close()
    assert tuple(sizes[0] // size for sizes in asked[-2:]) == factors


def test_the_state_of_a_row_that_leaves_is_copied_some_layers_at_a_time():
    """A recurrent state too: beside what there is lies one layer, not all eight."""

    class ALayer(NoLimit):
        def make_room(self, sizes):
            return min(1, len(sizes) - 1)

    gen = BatchGenerator(tiny_llama(), prefill_valve=ALayer())
    gen.decode_gate = Told()
    stay = [ArraysCache(1) for _ in range(8)]
    for layer in stay:
        layer[0] = mx.zeros((4, MIB // 4))
    mx.eval([layer[0] for layer in stay])
    left = [layer.extract(0) for layer in stay]
    for layer in stay:
        layer.filter(mx.array([1, 2, 3]))
    gen._generation_batch.prompt_cache = stay
    held = mx.get_active_memory()
    mx.reset_peak_memory()
    gen.settle([left])
    gen.close()
    # The next step finds them copied: it computes nothing for them.
    settled = mx.get_active_memory()
    mx.eval([layer[0] for layer in stay])
    assert mx.get_active_memory() == settled
    assert mx.get_peak_memory() - held < 6 * MIB
    assert settled - held < MIB


def test_entries_go_before_a_layer_is_copied_without_room():
    """One is copied at any rate: what only saves time gives it room first."""
    entries = [1, 2]

    class Full(NoLimit):
        def make_room(self, sizes):
            return 0 if entries else len(sizes)

        def relieve(self):
            return bool(entries and entries.pop())

    gate = Told()
    gate.make_way = lambda takes: pytest.fail("a layer is copied without room")
    gen = BatchGenerator(tiny_llama(), prefill_valve=Full())
    gen.decode_gate = gate
    layer = ArraysCache(1)
    layer[0] = mx.zeros((4, 4))
    gen._copy_layers([layer], (), lambda c: c.nbytes)
    gen.close()
    assert not entries


def test_a_step_waits_for_what_macos_takes_back_only_where_it_needs_that():
    """One whose buffers grow by 1 GiB. MLX gave 2.5 GiB back that macOS still charges
    for."""
    for grows, waits in ((0, False), (GIB, True)):
        mac = Mac(active=5 * GIB)
        limit = mac.limit(8 * GIB)
        limit.rest()
        mac.late = 5 * GIB // 2
        assert limit.opens(grows, 1)
        assert (limit.waited_s > 0) == waits


def test_a_step_opens_where_what_the_last_ones_took_has_room():
    """Beside the step before it takes 3 GiB, for which there is no room: that one ends
    first, and what a step takes alone decides."""
    peak = PeakMemory()
    mac = Mac(active=6 * GIB)
    limit = mac.limit(10 * GIB, peak)
    finished, limit._model = [], 3 * GIB
    limit._finish_work = lambda: finished.append(True)
    for active, took, is_price, is_alone, is_short in (
        (6, 3 * GIB, True, False, False),
        (8, GIB, True, True, True),
        (8, 3 * GIB, False, True, True),
        (8, GIB // 2, True, True, True),
    ):
        mac.active = active * GIB
        finished.clear()
        assert limit.opens(0, 1) and bool(finished) == is_alone
        limit.begin_step()
        peak.of_call = lambda took=took: mac.active + took
        limit.end_step(is_price)
        assert limit.was_tight == is_short
    # The one that copied caches says nothing, the lower one lets it fall slowly.
    assert limit._takes == {"plain": pytest.approx(0.9 * GIB), "beside": 3 * GIB}
    assert limit.opens(0, 1) and not limit.joins(GIB, 1)
    # Its own step, and that of the one that comes, which a step for two takes.
    assert limit.joins(2 * GIB - limit.step_needs, 0)
    assert limit.for_prompts() == 10 * GIB - limit.step_needs
    mac.active = int(9.2 * GIB)
    assert not limit.opens(0, 1)


def test_the_steps_of_the_warm_up_are_measured_and_none_is_held_back():
    """Nobody would make room for it. Each runs alone: with the small caches there, what
    a step beside another copies says nothing about an answer."""
    peak, mac = PeakMemory(), Mac(active=2 * GIB)
    limit = mac.limit(12 * GIB, peak)
    limit.model_is_loaded(warms_up=True)
    assert limit.for_mlx() == 11 * GIB
    for took, drafts in ((GIB, False), (GIB // 2, False), (3 * GIB, True)):
        mac.active = 12 * GIB
        assert limit.opens(0, 1, drafts) and limit.joins(GIB, 1)
        limit.begin_step()
        peak.of_call = lambda took=took: mac.active + took
        limit.end_step(True, drafts)
    mac.active = 2 * GIB
    limit.model_is_loaded()
    assert limit._takes == {"plain": pytest.approx(0.9 * GIB), "draft": 3 * GIB}
    # A row that comes needs a plain step more: drafts are no reason to wait.
    mac.active = 7 * GIB
    assert limit.opens(0, 1, True) and limit.step_needs == 3 * GIB
    assert limit.joins(0, 1)
    mac.active = 8 * GIB + 1
    assert not limit.opens(0, 1, True) and limit.opens(0, 1)


def test_what_the_warm_up_takes_raises_no_reserve():
    """Its checks take more than any request, and nothing waits for room."""
    mac = Mac(active=20 * GIB)
    limit = mac.limit(30 * GIB, has_highest=True)
    limit.model_is_loaded(warms_up=True)
    for active in (29.9, 20, 20):
        mac.active, mac.now = int(active * GIB), mac.now + 1
        limit.opens(0, 1)
    limit.model_is_loaded()
    limit.hold()
    assert limit.reserve == GIB


def test_a_step_with_drafts_writes_the_full_windows_anew():
    """The warm-up measures it with empty ones."""
    limit = Mac().limit(10 * GIB)
    limit._takes = {"plain": 1, "draft": 2}
    for may_draft, needs in ((True, 6 * GIB), (False, 2)):
        assert limit.opens(0, 2, may_draft, 6 * GIB) and limit.step_needs == needs
    gen, asked = BatchGenerator(tiny_llama()), []
    gen.decode_gate = Told()
    gen.decode_gate.opens = lambda *args: asked.append(args) or True
    gen.insert([[3, 7]], max_tokens=[2])
    while not gen._generation_batch.uids:
        gen.next()
    gen._generation_batch.window_bytes = lambda: 7
    gen.next()
    gen.close()
    assert asked == [(0, 1, False, 7)]


@pytest.mark.parametrize("rows, bits", [(1, 8), (2, 8), (2, None)])
def test_a_step_with_drafts_counts_what_it_unpacks(rows, bits):
    """Several rows of Qwen4 that check drafts unpack each quantized layer as a whole, one
    row what its tokens read. The warm-up did that too, with next to nothing in the cache.
    """
    wide = dict(MOE["text_config"], num_attention_heads=64, num_key_value_heads=64)
    model, limit, steps = tiny_qwen4(dict(MOE, text_config=wide)), Told(), []
    policy = KVPolicy() if bits is None else KVPolicy(bits=bits, group_size=32)
    options = dict(proposer=LookupProposer(2, 4), max_draft_tokens=3, kv_policy=policy)
    end_step, opens, asked = limit.end_step, limit.opens, set()

    def noted_opens(*args):
        if not limit._warms_up:
            asked.add(limit.unpacks)
        return opens(*args)

    def noted(is_price, has_drafted=False):
        took = limit._peak.of_call() - limit._before[0]
        # The first prices a draft is the warm-up's, for a row with hardly any cache.
        if has_drafted and not limit._warms_up:
            steps.append((took, limit.step_needs, limit.unpacks))
        end_step(is_price, has_drafted)

    limit.end_step, limit.opens = noted, noted_opens
    with Engine(model, memory_limit=limit, prefill_slice=256, **options) as engine:
        requests = [
            GenerationRequest(
                [3 + (i * 7 + row) % 50 for i in range(1500)], max_tokens=40
            )
            for row in range(rows)
        ]
        streams = [engine.submit(request) for request in requests]
        assert [len(list(stream)) for stream in streams] == [40] * rows
    # A token takes 16 KiB. One row reads up to 8 for each of the five of a step.
    if rows == 1:
        assert asked == {2 * 5 * 8 * 16 * 1024}
    both = [step for step in steps if step[2] and rows == 2]
    assert bool(both) == (rows == 2 and bits is not None) and (steps or rows == 1)
    for took, needs, _ in both:
        assert 20 * MIB < took <= needs + 8 * MIB


def test_little_waits_for_the_draft_head(tmp_path):
    """After a long run of plain steps all of it goes into the head in one call, beside a
    step that was not asked for it."""
    engine, proposer = head_engine(tmp_path, tiny_qwen35(), memory_limit=Told())
    fed, flush = [], proposer._flush
    proposer._flush = lambda uid: fed.append(len(proposer._pending[uid][1])) or flush(
        uid
    )
    with engine:
        engine.speculator.regulator.fixed = 0
        request = GenerationRequest(long_prompt(20), max_tokens=150)
        assert len(list(engine.submit(request))) == 150
    assert fed == [65, 65]


def test_what_a_cancelled_prompt_leaves_asks_for_no_room_where_nothing_is_copied():
    """The store takes the parts of a CacheList as they are, in a list of its own."""
    asked = []
    with Engine(
        tiny_qwen4(MOE), memory_limit=Told(), prefill_step_size=64, prefill_slice=64
    ) as engine:
        has_room_for = engine._has_room_for
        stream = engine.submit(GenerationRequest(long_prompt(2000), max_tokens=1))
        while not engine._gen.prompt_cache_nbytes:
            time.sleep(0.001)
        engine._has_room_for = lambda size: asked.append(size) or has_room_for(size)
        stream.cancel()
        assert list(stream) == []
        wait_for_an_entry(engine)
    assert asked[0] == 0


def test_full_windows_count_however_many_plain_steps_ran():
    """The next step with drafts copies them all the same. Only the buffers that are
    kept for it may go meanwhile."""
    limit, asked = Told(), []
    options = dict(proposer=LookupProposer(2, 4), max_draft_tokens=3)
    model = _tiny(gemma4_text, **GEMMA4_SHARED, final_logit_softcapping=None)
    with Engine(model, memory_limit=limit, **options) as engine:
        engine.speculator.proposer.min_match = 400  # from here on it finds no copy
        opens, batch = limit.opens, engine._gen._generation_batch

        def noted(grows, rows, may_draft, rebuilt):
            windows = [c for c in batch.prompt_cache if hasattr(c, "max_size")]
            asked.append((rebuilt, sum(c.nbytes for c in windows)))
            return opens(grows, rows, may_draft, rebuilt)

        limit.opens = noted
        list(engine.submit(GenerationRequest(long_prompt(60), max_tokens=60)))
    assert len(asked) > 40 and asked[-1][0] == asked[-1][1] > 0


def test_a_draft_that_is_refused_costs_less_the_next_time():
    """One that never runs is never measured: a price that is wrong would stay as long
    as somebody writes. What its windows take stays."""
    limit = Mac().limit(10 * GIB)
    limit._takes = {"plain": 1, "draft": 50 * GIB}
    opened = [limit.opens(0, 1, True, GIB) for _ in range(40)]
    assert 10 < opened.index(True) < 20 and all(opened[20:])
    assert limit.step_needs >= GIB


def test_a_step_ends_before_one_that_has_room_only_without_it():
    """A plain step beside another takes 1 GiB, and one that may draft 2 GiB alone."""
    mac = Mac(active=2 * GIB)
    limit = mac.limit(12 * GIB)
    limit.model_is_loaded()
    limit._takes = {"plain": GIB, "beside": GIB, "draft": 2 * GIB}
    mac.active = int(9.5 * GIB)
    limit._finish_work = lambda: setattr(mac, "active", 8 * GIB)
    assert limit.opens(0, 1, True) and limit._is_short


def test_the_room_is_reckoned_with_all_that_the_driver_holds():
    """It took it in the warm-up. Most readings of the last seconds do not know of it, and
    what MLX gave back is still counted."""
    mac = Mac(active=33 * GIB, pool=2 * GIB)
    limit = mac.limit(36 * GIB)
    limit.model_is_loaded(warms_up=True)
    for _ in range(40):
        mac.now += 0.1
        limit.rest()
    mac.driver = 216 * MIB
    limit.model_is_loaded()
    assert limit._room == 3 * GIB - 216 * MIB and mac.now < 6
    # It goes while the GPU has no work, and is there again with the next.
    used, mac.driver = limit.used(), 4 * MIB
    for _ in range(200):
        mac.now += 0.1
        assert limit.used() == used


@pytest.mark.parametrize("step", [0, GIB, 4 * GIB])
def test_a_start_without_room_says_how_much_is_enough(step):
    mac = Mac(active=2 * GIB)

    def start(size):
        limit = mac.limit(size)
        limit._takes["plain"] = step
        limit.model_is_loaded()

    with pytest.raises(LimitTooLow, match="--max-memory-bytes .* at least") as error:
        start(2 * GIB + 30 * MIB)
    least = int(str(error.value).split()[-1])
    start(least)
    with pytest.raises(LimitTooLow):
        start(least - memory.STARTS_DIFFER - 2 * MIB)


@pytest.mark.parametrize("is_first_call", [True, False])
def test_a_start_that_was_over_the_limit_is_none(is_first_call):
    """The first call of the warm-up runs as if there was no limit, to know what it takes
    then, and its checks are not held back. What is left behind them says nothing of it.
    """
    mac = Mac(active=2 * GIB)
    limit = mac.limit(3 * GIB, has_highest=True)
    limit.model_is_loaded(warms_up=True)
    mac.active = 3 * GIB + 20 * MIB
    limit.reading(), limit.hold()
    mac.active = 2 * GIB
    with pytest.raises(LimitTooLow) as error:
        (
            limit.note_short_request(300 * MIB)
            if is_first_call
            else limit.model_is_loaded()
        )
    least = int(str(error.value).split()[-1])
    assert least == 3 * GIB + 20 * MIB + memory.STARTS_DIFFER


def test_a_row_that_comes_needs_room_for_its_own_steps_too():
    """Else it pauses with the first one after it came."""
    peak = PeakMemory()
    mac = Mac(active=4 * GIB)
    limit = mac.limit(8 * GIB, peak)
    limit._is_alone = True
    limit.begin_step()
    peak.of_call = lambda: 5 * GIB
    limit.end_step(True)
    assert limit.opens(0, 1) and limit.step_needs == GIB
    for asks in (limit.has_room, limit.joins):
        assert asks(2 * GIB, 1) and not asks(2 * GIB + 1, 1)


@pytest.mark.parametrize("size, tight", [(8, 2), (80, 0)])
def test_steps_in_which_mlx_has_to_give_back_are_counted(size, tight):
    """They are slower, and nothing else shows it. Far from the limit it only keeps
    no more than it may: nothing has to go for that."""
    peak = PeakMemory()
    mac = Mac(active=6 * GIB, pool=GIB)
    limit = mac.limit(size * GIB, peak)
    limit.hold()
    for pool, most in ((GIB, 7 * GIB), (GIB // 2, 7.5 * GIB), (GIB, 9 * GIB)):
        mac.pool = GIB
        limit.begin_step()
        mac.pool, peak.of_call = pool, lambda most=most: most
        limit.end_step(True)
    assert limit.tight_steps == tight and limit.was_tight == bool(tight)


def test_only_a_step_with_the_same_rows_before_and_after_is_a_price():
    """Rows that come to others are copied in it, and the cache of one that ends beside
    others is cut out. The first and the last step of an answer alone are one."""

    class Noted(Told):
        def __init__(self):
            super().__init__()
            self.steps, self.gate = None, threading.Event()

        def hold(self):
            if self.steps is not None:
                self.gate.wait(20)
            return super().hold()

        def end_step(self, is_price, *args):
            if self.steps is not None:
                self.steps.append((is_price, self._rows))
            super().end_step(is_price, *args)

    limit = Noted()
    with Engine(tiny_llama(), memory_limit=limit, prefill_slice=8) as engine:
        limit.steps = []
        first = engine.submit(GenerationRequest([3, 7, 9], max_tokens=60))
        second = engine.submit(GenerationRequest(long_prompt(40), max_tokens=5))
        limit.gate.set()
        assert len(list(second)) == 5 and len(list(first)) == 60
    rows = [n for _, n in limit.steps]
    joined = rows.index(2)
    left = joined + rows[joined:].index(1)
    no_price = {joined, left - 1, left}
    assert [i for i, (is_price, _) in enumerate(limit.steps) if not is_price] == sorted(
        no_price
    )


@pytest.mark.parametrize("room, reserve", [(10 * GIB, GIB), (GIB // 4, 96 * MIB)])
def test_a_part_of_the_room_beside_the_model_stays_free(room, reserve):
    """For what the system takes back late: work waits until that much is free too."""
    mac = Mac(active=20 * GIB, python=GIB)
    limit = mac.limit(21 * GIB + room)
    assert limit.for_mlx() == 20 * GIB + room
    limit.model_is_loaded()
    assert limit.for_mlx() == 20 * GIB + room - reserve
    assert limit.describe()["reserve"] == reserve
    mac.late = room // 2
    limit.make_way(room // 2)
    assert 0 < limit.waited_s and mac.late <= room - reserve - room // 2


def test_twice_of_what_was_taken_of_the_reserve_stays_free_from_then_on():
    """How far macOS lags behind depends on what the model computes. What the load took
    says nothing about that, and no single moment may take all of the room."""
    mac = Mac(active=20 * GIB)
    limit, highest = mac.limit(30 * GIB), []
    limit._highest = lambda: highest.pop() if highest else 0
    highest.append(40 * GIB)
    limit.model_is_loaded(warms_up=True)
    limit.model_is_loaded()
    assert limit.reserve == GIB
    for over, reserve in (
        (-GIB, GIB),
        (-GIB // 2, GIB),
        (-GIB // 4, 3 * GIB // 2),
        (-GIB, 3 * GIB // 2),
        (GIB, 5 * GIB // 2),
    ):
        highest.append(30 * GIB + over)
        mac.now += 1
        limit.hold()
        assert limit.reserve == reserve
        mac.now += 1
        limit.hold()
    assert limit.for_mlx() == 30 * GIB - limit.reserve
    # The last answer does not end for it: it fits with what stays free at first.
    mac.active = 28 * GIB
    assert not limit.opens(0, 1)
    limit.is_last = True
    assert limit.opens(0, 1) and limit.hold() == 29 * GIB
    # Nobody comes in beside it into what stays free for the others.
    assert not limit.has_room(0, 1) and limit.reserve == 5 * GIB // 2


@pytest.mark.parametrize("taken", [0.04, 0.061, 0.082])
def test_a_moment_raises_the_reserve_once(taken):
    """What was taken is charged for up to 0.3 s, and read several times until then, the
    last time after the work stood still: against the reserve of then, not against the
    one it raised."""
    room, mac = 10 * GIB, Mac(active=20 * GIB)
    limit = mac.limit(30 * GIB, has_highest=True)
    limit.model_is_loaded()
    want = max(0.1, 2 * taken)
    for _ in range(2):
        mac.active, mac.late = limit.hold(), int(taken * room)
        for pause in (0.001, 0.05, 0.2, 2, 0.001, 1):
            limit.hold()
            limit.opens(0, 1)
            assert limit.reserve / room == pytest.approx(want, abs=1e-3)
            mac.sleep(pause)
        mac.active = 20 * GIB
        limit.hold()
        mac.now += 1
        limit.hold()
    # More than that is news, now against the higher reserve.
    mac.active = int(30 * GIB - limit.reserve + 0.1 * room)
    limit.hold()
    assert limit.reserve / room == pytest.approx(0.2, abs=1e-3)


def test_without_the_system_call_the_reserve_stays_as_it_is():
    """An older macOS, and Linux."""
    mac = Mac(active=20 * GIB)
    limit = mac.limit(30 * GIB)
    limit.model_is_loaded()
    mac.active = 30 * GIB
    limit.hold()
    assert limit.reserve == GIB


def test_what_others_hold_is_waited_for_but_not_for_ever():
    """8 GiB have room beside the model and 1 GiB that Python has held for long, also
    while an image takes 3 GiB. What does not go is the process's own."""
    mac = Mac(active=20 * GIB, python=GIB)
    limit = mac.limit(30 * GIB)
    limit.model_is_loaded()
    limit._least_reserve = GIB
    limit.note_requests(0)
    for waited, others, is_short in (
        (1, 0, True),
        (1, 3, True),
        (9, 3, True),
        (1, 3, False),
    ):
        mac.now += waited
        # The caches of the requests are none of it.
        mac.active = (20 + 4 + others) * GIB
        limit.note_requests(4 * GIB)
        assert limit.is_short_by_others(8 * GIB) == is_short
        assert not limit.is_short_by_others(8 * GIB + 1)
        if not others:
            limit.make_way(0)  # there was room: the wait begins with the next question
    # Also where the device has no room, which no reading here shows, there is an end.
    mac.active, mac.now = 24 * GIB, mac.now + 1
    limit.note_requests(4 * GIB)
    assert not limit.is_short_by_others(8 * GIB)
    limit.make_way(0)
    assert limit.is_short_by_others(8 * GIB)


def test_an_image_that_was_there_before_the_first_request_is_waited_for_too():
    """What the process holds itself is known from the end of the start on."""
    mac = Mac(active=20 * GIB)
    limit = mac.limit(30 * GIB)
    limit.model_is_loaded()
    mac.active, mac.now = 29 * GIB, 1
    limit.note_requests(0)
    assert limit.is_short_by_others(8 * GIB)


def test_a_step_on_its_way_is_not_what_others_hold():
    """What the process holds beside the requests is read when that step has ended."""
    mac = Mac(active=20 * GIB)
    limit = mac.limit(30 * GIB)
    limit.model_is_loaded()
    mac.active = 27 * GIB
    limit._finish_work = lambda: setattr(mac, "active", 24 * GIB)
    for _ in range(3):
        limit.note_requests(4 * GIB)
        assert limit.opens(0, 1) and limit._is_alone
        mac.active, mac.now = 27 * GIB, mac.now + 1
    assert limit._beside_requests.value == 20 * GIB


def test_the_search_for_a_new_buffer_ends(monkeypatch):
    """MLX can keep any number of that size, and without a GPU none is new."""
    taken = []
    monkeypatch.setattr(mx, "array", lambda value: taken.append(len(value)))
    monkeypatch.setattr(mx.metal, "is_available", lambda: bool(taken) or is_there)
    monkeypatch.setattr(mx, "get_active_memory", lambda: 0)
    monkeypatch.setattr(mx, "get_cache_memory", lambda: 0)
    for is_there in (False, True):  # noqa: B007 - read by the stub
        take_new_buffer()
        assert sum(taken) == (MIB if is_there else 0)


@pytest.mark.skipif(highest_since_last() is None, reason="the system does not say it")
def test_the_highest_use_is_that_since_the_last_time_it_was_asked():
    highest_since_last()
    array = mx.ones((256, MIB), mx.uint8)
    mx.eval(array)
    with_it = process_memory().used
    del array
    mx.synchronize()
    mx.clear_cache()
    assert highest_since_last() == pytest.approx(with_it, abs=16 * MIB)
    deadline = time.monotonic() + 5
    while process_memory().used > with_it - 200 * MIB and time.monotonic() < deadline:
        time.sleep(0.01)
    highest_since_last()
    assert highest_since_last() < with_it - 200 * MIB


def test_a_window_that_is_not_full_grows_in_the_steps_of_an_answer():
    """All sliding layers at once, every 256 tokens: a step that takes more than those
    before it. Full, it takes nothing new."""
    window = BatchRotatingKVCache(600, [0, 0])
    a_token = mx.zeros((2, 4, 1, 8))
    for n in range(700):
        before = 0 if window.keys is None else window.nbytes
        grows = _growth([window], 2, has_windows=True)(2)
        assert _growth([window], 2)(2) == 0
        window.update_and_fetch(a_token, a_token)
        mx.eval(window.keys, window.values)
        more = window.nbytes - before
        # The buffer of before lies there until the longer one is written.
        assert n == 0 or grows == (more + before if more else 0)
    full = _growth([window], 2, has_windows=True)
    assert window.keys.shape[2] == 600 and not full(2) and not full(2 * 64)


def test_a_window_grows_over_the_steps_an_answer_that_comes_back_has_room_for():
    """So many steps, each of one token: up to its full size and no further."""
    window = BatchRotatingKVCache(600, [0])
    window.update_and_fetch(*[mx.zeros((1, 4, 1, 8))] * 2)
    a_token = window.nbytes // 256
    grows = _growth([window], 1, has_windows=True)
    more = [grows(tokens) // a_token - 256 for tokens in (256, 512, 5000)]
    assert more == [1, 257, 344]


def test_a_model_that_leaves_no_room_ends_the_start():
    limit = Mac(active=20 * GIB).limit(20 * GIB + 30 * MIB)
    with pytest.raises(LimitTooLow, match="leaves no room for requests"):
        limit.model_is_loaded()


def test_the_stage_goes_up_at_once_and_back_when_nothing_gives_way():
    """Near the limit something gives way at every other call, and the log would say so
    each time."""
    mac = Mac(active=20 * GIB)
    limit = mac.limit(21 * GIB)
    limit.model_is_loaded()
    mac.active += 900 * MIB
    assert limit.enters("frees") and not limit.enters("frees")
    assert limit.enters("waits") and not limit.enters("frees")
    for _ in range(100):
        mac.now += memory.CALM_S / 2
        assert not limit.settles(False) and not limit.enters("waits")
    # With nobody there nothing gives way.
    assert limit.settles(True) and limit.stage == "normal"
    assert limit.enters("pauses")
    mac.now += memory.CALM_S
    assert limit.settles(False) and limit.stage == "normal"
    assert not limit.settles(False)


@pytest.mark.parametrize("left, loaded", [(1 << 30, 2), (1000, 0), (None, 1)])
def test_a_start_loads_stored_prompts_only_into_the_room_that_is_left(
    left, loaded, tmp_path
):
    """They would be given up again with the first prompt. None: what a file holds is
    more than what was said of it, and each is asked for before it is read."""
    options = dict(prompt_cache_dir=str(tmp_path), cache_identity=IDENTITY)
    with Engine(tiny_llama(), **options) as engine:
        for n in range(2):
            list(engine.submit(GenerationRequest([n + 2, 7, 11], max_tokens=2)))
    limit, sizes = Told(), []
    limit.left = lambda: left or 1 << 30
    if left is None:
        limit.admits = lambda size: sizes.append(size) or len(sizes) < 2
    with Engine(tiny_llama(), memory_limit=limit, **options) as engine:
        list(engine.submit(GenerationRequest([40, 41], max_tokens=1)))
        report = engine.health()["prompt_cache"]["persistent"]
    assert report["loaded_entries"] == loaded
    assert report["skipped"]["over_budget"] == 2 - loaded
    assert left is not None or min(sizes) > 1000


def test_a_file_is_asked_for_with_all_that_it_holds(tmp_path):
    """Checkpoints and the history of a draft head are read with the caches."""
    model = tiny_llama()
    with Engine(model) as engine:
        list(engine.submit(GenerationRequest(long_prompt(20), max_tokens=2)))
        ((key, entry),) = engine.prefix_store.entries()
    size = entry.nbytes
    entry.checkpoints = {5: {HEAD: [mx.zeros((256, 1024)), None]}}
    path, asked = str(tmp_path / "entry.safetensors"), []
    persist.write_entry(path, key, entry, "head")
    with pytest.raises(persist.NoRoomForEntry):
        persist.read_entry(path, {"head_digest": "head"}, asked.append)
    assert asked[0] >= size + MIB


def test_weights_are_read_in_parts_of_the_room_that_is_left():
    """Each is put together from two halves, which lie beside it: all in one go that
    is as much again as the weights."""

    def weights():
        for n in range(16):
            halves = [mx.full((8, MIB), n + k, mx.uint8) for k in range(2)]
            yield mx.concatenate(halves) + 1

    mx.synchronize()
    mx.clear_cache()
    held = mx.get_active_memory()
    limit = MemoryLimit(1 << 50, set_mlx_limit=lambda value: 1 << 50)
    limit.left = lambda: held + 300 * MIB - mx.get_active_memory()
    arrays = list(weights())
    mx.reset_peak_memory()
    limit.load(arrays)
    assert mx.get_active_memory() - held >= 256 * MIB
    assert mx.get_peak_memory() - held < 300 * MIB


def test_weights_without_room_are_refused_before_they_are_read():
    read = []
    for active, size, message in (
        (0, 7, None),
        # Beside a draft head, which is there already.
        (GIB, 7, "and the process 2.00 GiB beside them"),
        (0, 7.5, "take 7.50 GiB .* 1.00 GiB .* is 8.00 GiB"),
    ):
        limit = Mac(python=GIB, active=active).limit(8 * GIB)
        limit._read = lambda weights, size: read.append(size)
        weights = {"layer": [mx.zeros((int(size * 1024), MIB), mx.uint8)]}
        if message is None:
            limit.load(weights)
            continue
        with pytest.raises(LimitTooLow, match=message):
            limit.load(weights)
    assert read == [7 * GIB]


class Told(MemoryLimit):
    """A limit far away that finds no room where a test says so, once the warm-up is
    over. Nobody else holds what is short then."""

    def __init__(self, room=lambda: True):
        super().__init__(1 << 50, set_mlx_limit=lambda value: 1 << 50)
        self.room, self.asked = room, 0

    def is_short_by_others(self, needs):
        return False

    def opens(self, *args):
        self.asked += not self._warms_up
        return super().opens(*args) and (self._warms_up or self.room())

    def joins(self, more, rows=1):
        return self._warms_up or self.room()


def test_an_answer_alone_without_room_ends_with_what_is_written_and_a_reason(caplog):
    """No `length` and no `stop`: it is not finished."""
    limit = Told()
    limit.room = lambda: limit.asked < 6
    with Engine(tiny_llama(), memory_limit=limit) as engine:
        stream = engine.submit(GenerationRequest([3, 7, 11], max_tokens=50))
        written = []
        with pytest.raises(ContextTooLong, match="under the memory limit"):
            for event in stream:
                written.append(event)
        health = engine.health()
        limit.room = lambda: True
        assert len(list(engine.submit(GenerationRequest([5, 9], max_tokens=4)))) == 4
    # The token that was drawn goes out too.
    assert len(written) == 6 and all(event.finish_reason is None for event in written)
    assert health["memory_limit"]["ended"] == 1 and health["in_flight"] == 0
    assert "the answer ends here" in caplog.text


@pytest.mark.parametrize("fits", [True, False])
def test_the_last_answer_goes_on_without_drafts_before_it_ends(fits):
    """Its buffers have room for a token more, and not for as many as it may draft."""

    class OneToken(Told):
        def opens(self, grows, rows, may_draft=False, rebuilt=0):
            self.plain.append(not may_draft)
            has_room = self._warms_up or not may_draft and fits
            return super().opens(grows, rows, may_draft, rebuilt) and has_room

        plain = []

    model, options = tiny_qwen35(), dict(max_draft_tokens=3)
    request = GenerationRequest([7, 8, 9] * 5, max_tokens=30)
    with Engine(model, proposer=LookupProposer(2, 4), **options) as engine:
        want = [e.token for e in engine.submit(request)]
    limit = OneToken()
    with Engine(
        model, proposer=LookupProposer(2, 4), memory_limit=limit, **options
    ) as engine:
        limit.plain = []
        stream, got = engine.submit(request), []
        if fits:
            got = [e.token for e in stream]
        else:
            with pytest.raises(ContextTooLong, match="under the memory limit"):
                got.extend(e.token for e in stream)
        report = engine.health()["memory_limit"]
    assert got == (want if fits else want[: len(got)])
    # With drafts first, each step anew while there can be room for them again.
    assert limit.plain[:4] == [False, True] * 2 and limit.plain[-1]
    assert report["ended"] == (not fits) and report["pauses"] == 0


def test_a_prompt_that_goes_while_it_waits_to_join_holds_nobody_back():
    """The next round finds nobody who waits for room among the answers."""
    limit = Told()
    gen = BatchGenerator(wide_llama(), prefill_slice=64, prefill_batch_size=2)
    gen.decode_gate = limit
    gen.insert([long_prompt(20)], max_tokens=[90])
    while not gen._generation_batch.uids:
        gen.next()
    limit.joins = lambda more, rows=1: False
    (uid,) = gen.insert([long_prompt(30, 3)], max_tokens=[2])
    while not gen.join_held:
        gen.next()
    gen.remove([uid])
    assert not gen.join_held
    gen.close()


def test_entries_go_before_a_prompt_and_a_prompt_before_an_answer():
    """An answer has no room for its next step: the prompt cache goes, one entry at a
    time, then the prompt that is read beside it, which starts again when the answer
    has ended. Neither is lost."""
    limit, seen = Told(), []
    with Engine(tiny_llama(), prefill_slice=8, memory_limit=limit) as engine:
        gen = engine._gen
        for n in range(2):
            list(engine.submit(GenerationRequest([n + 1, 7, 11], max_tokens=2)))

        def room():
            reads = len(gen._prompt_batch.uids)
            if not gen._generation_batch.uids:
                return True
            seen.append((len(engine.prefix_store), reads))
            return not (len(engine.prefix_store) or reads) or not reads

        limit.room = room
        gate = threading.Event()
        limit.hold = lambda: gate.wait(10) and MemoryLimit.hold(limit)
        first = engine.submit(GenerationRequest([9, 3], max_tokens=30))
        second = engine.submit(GenerationRequest(long_prompt(200), max_tokens=3))
        gate.set()
        assert len(list(first)) == 30 and len(list(second)) == 3
        health = engine.health()
    assert first.restarts == 0 and second.restarts >= 1
    assert (
        health["memory_limit"]["evicted"]
        == 2
        == health["prompt_cache"]["evicted_for_memory"]
    )
    order = [
        state
        for state, before in zip(seen, [None, *seen[:-1]], strict=True)
        if state != before
    ]
    assert order.index((1, 1)) < order.index((0, 1)) < order.index((0, 0))


def test_a_step_without_room_takes_a_checkpoint_and_a_slower_one_does_not():
    """The next turn may start from it: that is worth more than a faster step."""

    class Tight(Told):
        steps = 0

        def end_step(self, *args):
            super().end_step(*args)
            self.was_tight, self.steps = True, self.steps + 1

    limit, counts = Tight(), []
    with Engine(tiny_hybrid(), memory_limit=limit) as engine:
        for needs in (0, 1):
            limit.room = lambda n=needs: engine.checkpoints_given_up >= n
            request = GenerationRequest(long_prompt(20, needs), max_tokens=10)
            assert len(list(engine.submit(request))) == 10
            counts.append(engine.health()["prompt_cache"]["checkpoints_given_up"])
    assert counts == [0, 1] and limit.ended == 0 and limit.steps >= 18


@pytest.mark.parametrize("bound_by", ["the process", "the device"])
def test_entries_go_before_a_prompt_is_read_in_small_pieces(bound_by):
    """They fill the room beside the model sooner or later: that is no reason to read
    every prompt from then on 64 tokens at a time. Where the device has no more room
    the limit of the process is none of the reasons."""
    calls, is_small = [], lambda: len(engine.prefix_store) > 0
    with Engine(tiny_llama(), memory_limit=Told()) as engine:
        for n in range(2):
            list(engine.submit(GenerationRequest([n + 2, 7, 11], max_tokens=2)))
        valve, begin = engine.prefill_valve, engine.prefill_valve.begin
        valve.begin = lambda tokens: calls.append(tokens) or begin(tokens)
        valve._active, valve._pool, valve._outside = [lambda: 0] * 3
        valve._by_all = valve._share = lambda tokens, **_: tokens
        valve.grows, much = lambda tokens: 0, lambda: 1 << 40
        room = lambda: 64 if is_small() else 1 << 30  # noqa: E731
        by_process = bound_by == "the process"
        valve._limit, valve._free = (room, much) if by_process else (much, room)
        # The free memory is read anew each time.
        valve.recommended, valve._clock = 0, itertools.count(1 << 40, 9).__next__
        list(engine.submit(GenerationRequest(long_prompt(401), max_tokens=2)))
        evicted = engine.health()["memory_limit"]["evicted"]
    assert (calls[0], evicted) == ((400, 2) if by_process else (64, 0))


class Shared(MemoryLimit):
    """`room` beside the model, of which `others` hold some that nobody asked for, in
    buffers of MLX: the system charges for them too."""

    others = 0

    def __init__(self, room=GIB):
        super().__init__(
            at_rest().used + room,
            process=self.process_with_others,
            active=lambda: int(mx.get_active_memory()) + self.others,
            set_mlx_limit=lambda value: 1 << 50,
        )

    def process_with_others(self):
        used, peak, graphics = process_memory()
        if graphics is not None:
            graphics += self.others
        return ProcessMemory(used + self.others, peak, graphics)


@pytest.mark.parametrize("answers", [1, 2])
@pytest.mark.parametrize("goes", [True, False])
def test_what_others_hold_for_a_moment_ends_no_answer(answers, goes, monkeypatch):
    """An image that is read takes all of the room, and each answer has room alone. Only
    what does not go at all ends them, each with the same reason: also the one that had
    paused and comes back to no room."""
    monkeypatch.setattr(memory, "SETTLED_WINDOW_S", 10 if goes else 0.5)
    limit, ends = Shared(), []
    with Engine(tiny_llama(), memory_limit=limit) as engine:
        streams = [
            engine.submit(GenerationRequest(long_prompt(20 + n), max_tokens=400))
            for n in range(answers)
        ]
        for stream in streams:
            stream.next_event()
        limit.others = GIB
        if goes:
            threading.Timer(0.5, setattr, (limit, "others", 0)).start()
        for stream in streams:
            try:
                ends.append(len(list(stream)))
            except ContextTooLong as error:
                ends.append(str(error))
        report = engine.health()["memory_limit"]
    assert report["ended"] == (0 if goes else answers)
    if goes:
        assert ends == [399] * answers
    else:
        assert all("the answer ends here" in end for end in ends)


def test_a_prompt_too_waits_for_what_others_hold():
    """One that comes right behind an image, after nobody was there for a while."""
    limit = Shared()
    with Engine(tiny_llama(), memory_limit=limit) as engine:
        time.sleep(0.3)
        limit.others = GIB
        threading.Timer(0.5, setattr, (limit, "others", 0)).start()
        request = GenerationRequest(long_prompt(300), max_tokens=3)
        assert len(list(engine.submit(request))) == 3


@pytest.mark.parametrize("answers", [0, 1])
def test_nothing_runs_when_the_wait_shows_that_there_is_no_room(answers):
    """What the prompt waited for does not go for a second: it takes all of the room."""

    class Late(Shared):
        is_due = False

        def make_way(self, takes):
            if not self.is_due:
                return super().make_way(takes)
            self.is_due, self.others = False, GIB
            threading.Timer(1, setattr, (self, "others", 0)).start()
            return False

    limit, beside = Late(), []
    with Engine(tiny_llama(), memory_limit=limit, prefill_slice=64) as engine:
        valve, observe = engine.prefill_valve, engine.prefill_valve.observe
        valve._active = limit._active
        valve.observe = lambda tokens: beside.append(limit.others) or observe(tokens)
        others = [GenerationRequest(long_prompt(20), max_tokens=400)] * answers
        streams = [engine.submit(request) for request in others]
        for stream in streams:
            stream.next_event()
        limit.is_due = True
        streams.append(engine.submit(GenerationRequest(long_prompt(300), max_tokens=3)))
        ends = [len(list(stream)) for stream in streams]
    assert ends == [399] * answers + [3]
    assert not limit.is_due and not any(beside)


def test_the_first_prompt_waits_beside_an_image_too():
    """Nothing but the warm-up was measured: that is no reason to refuse it."""
    limit = Shared(150 * MIB)
    with Engine(wide_llama(), memory_limit=limit, prefill_slice=256) as engine:
        engine.prefill_valve._active = limit._active
        time.sleep(0.3)
        limit.others = 150 * MIB
        threading.Timer(0.5, setattr, (limit, "others", 0)).start()
        request = GenerationRequest(long_prompt(200), max_tokens=3)
        assert len(list(engine.submit(request))) == 3


def test_a_prompt_that_is_too_long_is_refused_at_once():
    """Python holds more than at the start by now: nobody waits for that to go. What the
    process of the tests takes meanwhile would be others, so MLX alone counts."""
    limit, waits = Shared(300 * MIB), []
    limit.others = 64 * MIB
    rest = limit.limit - 300 * MIB - int(mx.get_active_memory())
    limit._process = lambda: ProcessMemory(
        rest + int(mx.get_active_memory() + mx.get_cache_memory()), 0, None
    )
    with Engine(wide_llama(), memory_limit=limit) as engine:
        wait = engine._waits_for_others
        engine._waits_for_others = lambda *args: waits.append(wait(*args)) or waits[-1]
        time.sleep(0.3)
        with pytest.raises(ContextTooLong, match="does not fit in memory"):
            list(engine.submit(GenerationRequest(long_prompt(16000), max_tokens=3)))
    assert waits == [False]


def test_an_image_alone_is_read_though_its_block_was_never_measured():
    """By the price of a narrow call its block has no room, and it cannot be cut."""
    limit = Shared(400 * MIB)
    with Engine(gemma_with_blocks(), memory_limit=limit) as engine:
        call = _Call(64, 64, 1, 4 * (limit.for_prompts() - limit._active()) // 5)
        engine.prefill_valve._measured[6, 6, 1] = deque([call])
        request = GenerationRequest(prompt_of(100), max_tokens=3, spans=[block(0, 96)])
        ends = [outcome(engine.submit(request)) for _ in range(2)]
    assert [(len(tokens), error) for _, tokens, error in ends] == [(3, None)] * 2


def test_an_image_that_is_the_last_waits_for_what_others_hold():
    """It may run with less than the price of a narrow call says, and waits for that."""
    limit = Shared(400 * MIB)
    with Engine(gemma_with_blocks(), memory_limit=limit) as engine:
        call = _Call(64, 64, 1, 4 * (limit.for_prompts() - limit._active()) // 5)
        engine.prefill_valve._measured[6, 6, 1] = deque([call])
        engine.prefill_valve._active = limit._active
        time.sleep(0.3)
        limit.others = 400 * MIB
        threading.Timer(1, setattr, (limit, "others", 0)).start()
        request = GenerationRequest(prompt_of(100), max_tokens=3, spans=[block(0, 96)])
        _, tokens, error = outcome(engine.submit(request))
    assert (len(tokens), error) == (3, None)


def test_the_first_token_of_a_prompt_needs_room_too():
    """Nobody decodes yet, and what is read is quantized for it. Without room it ends
    with the reason before anything of that is computed."""

    class NoJoin(Told):
        def joins(self, more, rows):
            super().joins(more, rows)
            asked.append(more)
            return not is_full

    asked, is_full, model = [], False, wide_llama()
    with Engine(model, memory_limit=NoJoin(), prefill_slice=256) as engine:
        asked.clear()
        for tokens in (200, 257):
            list(engine.submit(GenerationRequest(long_prompt(tokens), max_tokens=1)))
        is_full = True
        with pytest.raises(ContextTooLong, match="no room for its first token"):
            list(engine.submit(GenerationRequest(long_prompt(99, 3), max_tokens=9)))
        assert engine.stalls_refused == 1 and engine.health()["in_flight"] == 0
    # The token behind 256 makes each buffer longer by as many again.
    short, longer, *_ = asked
    assert longer - short >= 256 * 32 * 1024


def test_a_prompt_is_quantized_some_layers_at_a_time_where_it_is_tight():
    """All at once its exact layers would lie beside all of the quantized ones."""
    gen = BatchGenerator(tiny_llama(), prefill_valve=NoLimit())
    gen.decode_gate, copied = Told(), []
    copy_layers = gen._copy_layers

    def noted(stay, left, takes):
        copied.append({type(cache).__name__ for cache in stay})
        copy_layers(stay, left, takes)

    gen._is_tight, gen._copy_layers = lambda *_: True, noted
    cache = make_request_cache(gen.model, KVPolicy(bits=8))
    gen.insert([long_prompt(30)], max_tokens=[2], caches=[cache])
    while not gen._generation_batch.uids:
        gen.next()
    gen.close()
    assert {"BatchQuantizedKVCache"} in copied[:-1]


@pytest.mark.parametrize("is_hard", [True, False])
def test_a_copy_without_room_goes_as_before_or_buffer_by_buffer(is_hard, monkeypatch):
    """Under the limit each buffer waits for the one before it to leave; one is less
    than what stays free. Without the flag a layer is one piece, as it always was."""

    class Full(NoLimit):
        def make_room(self, sizes):
            return 0

    gen = BatchGenerator(tiny_llama(), prefill_valve=Full())
    layers = [ArraysCache(2), ArraysCache(2), ArraysCache(1)]
    for layer in layers:
        layer[0] = mx.zeros((4, 4)) + 1
    for layer in layers[:2]:
        layer[1] = mx.zeros((8, 8)) + 1
    order, finish = [], mx.synchronize
    if is_hard:
        gen.decode_gate = Told()
        gen.decode_gate.make_way = order.append
    monkeypatch.setattr(mx, "synchronize", lambda: order.append("done") or finish())
    gen._copy_layers(layers, (), lambda c: c.nbytes)
    monkeypatch.undo()
    gen.close()
    small, large = [64, "done"], [256, "done"]
    assert order == ([*small, *large] * 2 + small if is_hard else ["done"] * 3)


@pytest.mark.parametrize("is_hard", [True, False])
def test_rows_are_read_ahead_for_no_wider_a_call_than_had_room(is_hard):
    """They would take the memory for which the call was cut."""
    valve, widths = NoLimit(), []
    valve.width = lambda wanted: min(wanted, 64)
    gen = BatchGenerator(wide_llama(), prefill_valve=valve, prefill_slice=256)
    gen.decode_gate = Told() if is_hard else None
    scope = gen._scope_of
    gen._scope_of = lambda rows, ahead: widths.append(ahead) or scope(rows, ahead)
    gen.insert([long_prompt(600)], max_tokens=[2])
    gen.next()
    gen.close()
    assert widths == [64 if is_hard else 256]


def test_without_the_flag_the_valve_reckons_as_before():
    """A window that grows in single steps is news for the limit alone."""
    window = BatchRotatingKVCache(600, [0])
    window.update_and_fetch(*[mx.zeros((1, 4, 1, 8))] * 2)
    for _ in range(255):
        window.update_and_fetch(*[mx.zeros((1, 4, 1, 8))] * 2)
    valve = PrefillValve(recommended=0)
    gen = BatchGenerator(tiny_llama(), prefill_valve=valve)
    gen._tell_valve(1, 256, [window])
    assert valve.grows(1) == 0
    gen.close()


def test_rows_read_ahead_go_before_entries_and_prompts():
    """They cost a read of the disk, and nothing that somebody wrote."""

    class Ahead:
        ahead_bytes = 1

        def give_back(self, seconds):
            assert seconds == 0  # no answer waits for a disk
            self.ahead_bytes = 0

    with Engine(tiny_llama(), memory_limit=Told()) as engine:
        list(engine.submit(GenerationRequest([2, 7, 11], max_tokens=2)))
        engine._ahead = Ahead()
        # What only makes a step faster takes none of them.
        assert engine._evict_one() and len(engine.prefix_store) == 1
        assert engine._ahead.ahead_bytes == 0
        assert engine._evict_one() and len(engine.prefix_store) == 0
        engine._ahead = None


def test_a_limit_that_is_too_low_is_no_crash(capsys):
    """Found before the warm-up, and after it when it has measured a step."""
    full, tight = Told(), Told()
    full.limit = full.used() + MIB
    is_loaded, seen = tight.model_is_loaded, []

    def note(warms_up=False):
        seen.append(dict(tight._takes))
        if not warms_up:
            tight.limit = tight.used() + MIB
        is_loaded(warms_up)

    tight.model_is_loaded = note
    for limit in (full, tight):
        with pytest.raises(EngineDead, match="^--max-memory-bytes .* at least"):
            Engine(tiny_llama(), memory_limit=limit).start()
    before, after = seen
    assert not before and after["plain"] >= 0
    assert "Traceback" not in capsys.readouterr().err


class Beside(MemoryLimit):
    """`room` beside what MLX holds now, and nothing else is charged for."""

    def __init__(self, room):
        def process():
            held = int(mx.get_active_memory() + mx.get_cache_memory())
            return ProcessMemory(held, held, held)

        held = at_rest() and int(mx.get_active_memory())
        super().__init__(held + room, process=process, highest=lambda: None)


@pytest.mark.parametrize("prompts, room", [(1, 54), (2, 54), (1, -8)])
def test_a_start_has_room_for_the_smallest_piece_of_a_prompt(prompts, room):
    """With less no request would get an answer. The value that the message names is
    enough for short ones."""
    model = wide_llama(256)

    def answers(limit):
        with Engine(model, memory_limit=limit) as engine:
            streams = [
                engine.submit(GenerationRequest(long_prompt(60, n), max_tokens=5))
                for n in range(prompts)
            ]
            return [len(list(stream)) for stream in streams]

    tight = Beside(room * MIB)
    with pytest.raises(EngineDead, match="--max-memory-bytes .* at least") as error:
        answers(tight)
    least = int(str(error.value).split()[-1])
    del error  # its frames hold the cache of the warm-up
    tight = Beside(0)
    tight.limit = least
    assert answers(tight) == [5] * prompts
    mx.set_memory_limit(1 << 40)


@pytest.mark.parametrize("has_lookup", [True, False])
def test_what_ran_before_does_not_decide_whether_a_prompt_fits(has_lookup):
    """It has room alone. A short answer before it measures little or nothing."""
    lookup = dict(proposer=LookupProposer(2, 4), max_draft_tokens=3)
    model, ends = wide_llama(), []
    for before in (0, 2, 20):
        limit = Beside(142 * MIB)
        options = lookup if has_lookup else {}
        with Engine(model, memory_limit=limit, prefill_slice=256, **options) as engine:
            if before:
                short = GenerationRequest(long_prompt(20, 3), max_tokens=before)
                assert len(list(engine.submit(short))) == before
            long = GenerationRequest(long_prompt(700, 6), max_tokens=60)
            ends.append(len(list(engine.submit(long))))
        mx.set_memory_limit(1 << 40)
    assert ends == [60] * 3


def test_an_image_that_begins_while_the_peak_is_read_is_not_in_it():
    """Whether another thread takes memory and how much there was are one reading."""
    peak, of_call, began = PeakMemory(), PeakMemory.of_call, []

    def encode():
        with peak.shared():
            began.append(True)

    def read():
        thread = threading.Thread(target=encode, daemon=True)
        thread.start()
        thread.join(0.3)
        return bool(began), of_call(peak)

    peak.begin()
    peak.of_call = read
    has_begun, took = peak.of_call_alone()
    assert not has_begun and took is not None


def answers_beside(has_lookup, begin=lambda steps: None, end=lambda steps, limit: None):
    """How many tokens an answer and three later ones get with room for them on each
    machine, and whether one of the later ones had drafts. `begin` and `end` run with
    each step, and get what the steps before had of drafts."""
    options = dict(prefill_slice=256)
    if has_lookup:
        options |= dict(proposer=LookupProposer(2, 4), max_draft_tokens=3)
    limit, steps, written = Beside(280 * MIB), [], []
    begin_step, end_step = limit.begin_step, limit.end_step

    def begins():
        begin_step()
        begin(steps)

    def ends(is_price, has_drafted=False):
        end_step(is_price, has_drafted)
        steps.append(has_drafted)
        end(steps, limit)

    def answer(*prompt, tokens):
        request = GenerationRequest(long_prompt(*prompt), max_tokens=tokens)
        written.append(0)
        with contextlib.suppress(ContextTooLong):
            for _ in engine.submit(request):
                written[-1] += 1

    with Engine(wide_llama(), memory_limit=limit, **options) as engine:
        limit.begin_step, limit.end_step = begins, ends
        answer(1700, tokens=60)
        before = len(steps)
        assert before > 8
        for length in (20, 200, 1700):
            answer(length, 3, tokens=40)
        return written, any(steps[before:])


@pytest.mark.parametrize("has_lookup", [True, False])
def test_what_an_image_takes_inside_a_step_is_no_price_of_the_step(has_lookup):
    """It is encoded while a step runs, and takes more than there is room for."""
    prices = []

    def encode():
        with PEAK.shared():
            mx.eval(mx.ones((300, MIB), mx.uint8))

    def begin(steps):
        if len(steps) in (5, 6, 7):
            thread = threading.Thread(target=encode)
            thread.start()
            thread.join()

    def end(steps, limit):
        prices.append(max(limit._takes.values()))

    assert answers_beside(has_lookup, begin, end) == ([60, 40, 40, 40], has_lookup)
    assert max(prices) < 200 * MIB


@pytest.mark.parametrize("has_lookup", [True, False])
def test_a_wrong_price_of_a_step_keeps_no_later_request_out(has_lookup):
    """Where nobody says that it took the memory the answer may end for it. The next
    request starts from what the warm-up measured, with its drafts."""

    def end(steps, limit):
        if len(steps) == 9:
            limit._takes["plain"] = float(GIB)

    written, has_drafted = answers_beside(has_lookup, end=end)
    assert written[0] < 60  # the price was believed
    assert (written[1:], has_drafted) == ([40, 40, 40], has_lookup)


@pytest.mark.parametrize("rows", [1, 3])
def test_drafts_without_room_take_nothing_from_anybody(rows):
    """The answers go on with plain steps, and nobody asks for room a second time."""
    limit, relieved = Told(), []
    options = dict(proposer=LookupProposer(2, 4), max_draft_tokens=3)
    with Engine(tiny_qwen35(), memory_limit=limit, **options) as engine:
        list(engine.submit(GenerationRequest([2, 7, 11], max_tokens=2)))
        opens, relieve = limit.opens, engine._relieve_decode
        limit.opens = lambda grows, rows, drafts, _: not drafts and opens(grows, rows)
        engine._relieve_decode = lambda gen: relieved.append(gen) or relieve(gen)
        cycles = engine.speculator.cycles
        requests = [
            GenerationRequest([7, 8, 9 + n] * 5, max_tokens=30) for n in range(rows)
        ]
        streams = [engine.submit(request) for request in requests]
        assert [len(list(stream)) for stream in streams] == [30] * rows
        assert engine.speculator.cycles == cycles and not relieved
        report = engine.health()["memory_limit"]
    assert (report["evicted"], report["pauses"], report["stage"]) == (0, 0, "normal")


@pytest.mark.parametrize("ends_by", ["length", "stop"])
def test_an_answer_without_room_that_has_its_text_ends_as_it_would(ends_by):
    """Its last token is drawn: no step is needed for it."""
    sampling = SamplingParams(temperature=2.0, seed=5)  # else it repeats itself
    request = GenerationRequest([3, 7, 11], max_tokens=50, sampling=sampling)
    with Engine(tiny_llama()) as engine:
        tokens = [event.token for event in engine.submit(request)]
    if ends_by == "length":
        request.max_tokens = 6
    else:
        request.stop_sequences = [tokens[4:6]]
    with Engine(tiny_llama()) as engine:
        want = [(e.token, e.finish_reason) for e in engine.submit(request)]
    limit = Told()
    limit.room = lambda: limit.asked < 6
    with Engine(tiny_llama(), memory_limit=limit) as engine:
        got = [(e.token, e.finish_reason) for e in engine.submit(request)]
        report = engine.health()["memory_limit"]
    assert got == want and got[-1][1] == ends_by and report["ended"] == 0


def test_copies_that_only_save_time_later_are_left_out_without_room():
    """The system block as an entry of its own, and the state at a boundary."""
    limit, asked = Told(), []
    limit.admits = lambda size: bool(asked.append(size)) or is_roomy
    for is_roomy in (True, False):
        with Engine(tiny_hybrid(), memory_limit=limit) as engine:
            request = GenerationRequest(
                long_prompt(40), max_tokens=3, boundaries=[20], system_end=20
            )
            assert len(list(engine.submit(request))) == 3
            entries = {len(key): e for key, e in engine.prefix_store.entries()}
        assert (20 in entries) == is_roomy and 43 in entries
        assert bool(entries[43].checkpoints) == is_roomy
    assert min(asked) > 0


@pytest.mark.parametrize("is_roomy", [True, False])
def test_a_prompt_that_is_cut_short_is_quantized_for_the_store_only_with_room(is_roomy):
    """It was read at model precision, and its caches lie there until the copy is done."""
    limit, asked = Told(), []
    limit.admits = lambda size: bool(asked.append(size)) or is_roomy
    options = dict(kv_policy=KVPolicy(bits=8), prefill_slice=8)
    with Engine(tiny_llama(), memory_limit=limit, **options) as engine:
        gen, next_ = engine._gen, engine._gen.next
        stream = engine.submit(GenerationRequest(long_prompt(400), max_tokens=3))

        def step():
            out = next_()
            if gen._prompt_batch.uids and len(gen._prompt_batch.tokens[0]) > 50:
                stream.cancel()
            return out

        gen.next = step
        assert list(stream) == []
        list(engine.submit(GenerationRequest([3, 7], max_tokens=1)))
        lengths = [len(key) for key, _ in engine.prefix_store.entries()]
    assert any(50 < n < 400 for n in lengths) == is_roomy and max(asked) > 0


def test_a_file_that_goes_while_it_is_counted_hides_no_other(tmp_path, monkeypatch):
    """The folder of another process would count for nothing."""
    for name in ("first", "second"):
        (tmp_path / name).write_bytes(bytes(100))
    files = persist._files(str(tmp_path))
    (tmp_path / "first").unlink()
    monkeypatch.setattr(persist, "_files", lambda folder: files)
    assert persist._namespace_bytes(str(tmp_path)) == 100


def test_head_and_image_part_are_read_under_the_limit(tmp_path, monkeypatch):
    """The size of each is known before a byte of it is read. An image part without
    room ends the start: beam does not go on as if nobody had asked for it."""
    from tests.test_speculative import synthetic_head_checkpoint

    model, sizes = tiny_qwen35(), []
    path = synthetic_head_checkpoint(tmp_path, model, "beam")

    def read(weights):
        sizes.append(sum(a.nbytes for _, a in tree_flatten(weights)))

    head, _ = load_bundled_head(model, path, read)
    assert sizes == [sum(a.nbytes for _, a in tree_flatten(head.parameters()))]

    class Provider:
        supports = staticmethod(lambda config: True)
        load = staticmethod(lambda *args, **kwargs: Frontend())

    class Frontend:
        name = "stub"

        def __init__(self):
            self.tower = {"weight": mx.zeros((4, 4))}

        def encode(self):
            pass

    monkeypatch.setattr(modalities, "providers", lambda: ([Provider], None))
    limit = Mac(active=8 * GIB).limit(8 * GIB)
    with pytest.raises(LimitTooLow, match="--max-memory-bytes"):
        modalities.load_frontend(model, path, {}, StubTokenizer(), read=limit.load)


def test_the_limit_is_in_the_metrics():
    health = {"memory_limit": {"bytes": 7, "used": 5, "pauses": 3, "ended": 2}}
    for source, values in ((health, "7532"), ({"memory_limit": None}, "0000")):
        lines = render(source, "m").splitlines()
        names = ("bytes", "used_bytes", "pauses_total", "ended_total")
        for name, value in zip(names, values, strict=True):
            assert f'mlx_beam_memory_limit_{name}{{model="m"}} {value}' in lines


ENDPOINTS = {
    "/v1/completions": {"prompt": "w1"},
    "/v1/chat/completions": {"messages": [{"role": "user", "content": "w1"}]},
    "/v1/messages": {"messages": [{"role": "user", "content": "w1"}]},
    "/v1/responses": {"input": "w1"},
}


def test_a_prompt_that_is_read_waits_as_it_is_for_room_among_the_answers():
    """An entry goes for it first. It is not read twice, another prompt does not come
    in beside it, and both are answered once the first answer has ended."""

    class OneAnswer(Told):
        def joins(self, more, rows):
            super().joins(more, rows)
            return self._warms_up or not engine._gen._generation_batch.uids

    limit, seen, streams = OneAnswer(), [], []
    with Engine(tiny_llama(), memory_limit=limit, prompt_concurrency=2) as engine:
        list(engine.submit(GenerationRequest(long_prompt(50, 9), max_tokens=2)))
        gen, next_ = engine._gen, engine._gen.next
        read, gate = gen._counters.prompt_tokens, threading.Event()

        def submit(n, tokens):
            request = GenerationRequest(long_prompt(n, n), max_tokens=tokens)
            streams.append(engine.submit(request))

        def step():
            gate.wait(20)
            out = next_()
            if gen.join_held:
                if not seen:
                    submit(40, 3)
                seen.append((len(gen._prompt_batch.uids), len(engine.prefix_store)))
            return out

        gen.next = step
        submit(20, 30)
        submit(30, 3)
        gate.set()
        assert len(list(streams[0])) == 30
        assert [len(list(stream)) for stream in streams[1:]] == [3, 3]
        read = gen._counters.prompt_tokens - read
    assert read == 20 + 30 + 40 - 3
    assert len(seen) >= 20 and seen[0] == (1, 1) and set(seen[1:]) == {(1, 0)}
    assert limit.evicted >= 1 and [stream.restarts for stream in streams] == [0] * 3


def test_a_prompt_alone_may_take_the_room_of_the_next_step():
    """It is kept for answers that are written, not for one that has ended."""

    class Alone(Told):
        def opens(self, *args):
            self._takes["beside"] = float(1 << 60)  # each waits for the last one
            return super().opens(*args)

    limit, kept = Alone(), []
    with Engine(tiny_llama(), memory_limit=limit) as engine:
        valve, begin = engine.prefill_valve, engine.prefill_valve.begin
        valve.begin = lambda tokens: kept.append(limit.step_needs) or begin(tokens)
        list(engine.submit(GenerationRequest(long_prompt(20), max_tokens=5)))
        assert limit.step_needs > 0
        list(engine.submit(GenerationRequest(long_prompt(30, 3), max_tokens=2)))
    assert set(kept) == {0}


@pytest.mark.parametrize("has_stream", [True, False])
@pytest.mark.parametrize("path", ENDPOINTS)
def test_a_client_gets_the_text_so_far_and_then_why_it_ended(path, has_stream):
    """The same on every endpoint: no stop reason, which would make it an answer.
    Without a stream there is the error alone."""
    limit = Told()
    with Engine(tiny_llama(), memory_limit=limit) as engine:
        httpd = BeamServer(Served(engine, StubTokenizer(), "tiny"), "127.0.0.1", 0)
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        after = limit.asked + 8
        limit.room = lambda: limit.asked < after
        most = "max_output_tokens" if path.endswith("responses") else "max_tokens"
        body = {**ENDPOINTS[path], most: 50, "stream": has_stream}
        status, _, raw = call(httpd, "POST", path, body)
        httpd.shutdown()
    if not has_stream:
        answer = json.loads(raw)
        assert status == 400 and "under the memory limit" in json.dumps(answer["error"])
        assert not {"choices", "content", "output"} & set(answer)
        return
    events = [json.loads(p) for p in sse_payloads(raw) if p != "[DONE]"]
    kinds = [event.get("type") for event in events]
    assert status == 200 and "under the memory limit" in json.dumps(events[-1])
    if path.endswith("completions"):
        choices = [c for event in events[:-1] for c in event["choices"]]
        assert "".join(
            c.get("text") or c["delta"].get("content") or "" for c in choices
        )
        assert not any(c["finish_reason"] for c in choices)
    elif path.endswith("messages"):
        assert "content_block_delta" in kinds and kinds[-1] == "error"
        assert "message_delta" not in kinds
    else:
        assert kinds[-2:] == ["response.failed", "error"]
        assert "response.completed" not in kinds and "response.incomplete" not in kinds
        assert events[-2]["response"]["output"][0]["content"][0]["text"]


def test_nothing_is_held_and_nothing_asked_without_a_limit():
    with Engine(tiny_llama()) as engine:
        assert engine.memory_limit is None and engine._gen.decode_gate is None
        assert engine.health()["memory_limit"] is None
        assert engine.prefill_valve._limit() is None


@pytest.mark.parametrize("platform, is_told", [("linux", True), ("darwin", False)])
def test_glibc_is_told_under_a_limit_to_keep_no_large_blocks(
    platform, is_told, monkeypatch
):
    told = []
    libc = SimpleNamespace(mallopt=lambda *args: told.append(args))
    monkeypatch.setattr(memory, "_LIBC", libc)
    monkeypatch.setattr(memory.sys, "platform", platform)
    MemoryLimit(GIB, process=lambda: ProcessMemory(0, 0, None))
    # M_MMAP_THRESHOLD of <malloc.h>
    assert told == ([(-3, MIB)] if is_told else [])


FREED = """
import ctypes, threading
from mlx_beam.engine.memory import MemoryLimit, process_memory

libc, kept = ctypes.CDLL(None), 0
libc.malloc.restype, libc.malloc.argtypes = ctypes.c_void_p, [ctypes.c_size_t]
libc.free.argtypes = [ctypes.c_void_p]


def take(mib):
    block = libc.malloc(mib << 20)
    ctypes.memset(block, 1, mib << 20)
    return block


def answers():
    # Buffers that grow by 4 MiB, each into a longer one, as the caches of answers do.
    global kept
    for rows in (1, 3, 2, 3, 1, 2):
        blocks = [take(4) for _ in range(4 * rows)]
        for step in range(2, 7):
            for i, block in enumerate(blocks):
                blocks[i] = take(4 * step)
                libc.free(block)
            held = 4 * rows * 4 * step << 20
            kept = max(kept, process_memory().used - start - held)
        for block in blocks:
            libc.free(block)


MemoryLimit(1 << 50)
start = process_memory().used
worker = threading.Thread(target=answers)
worker.start()
worker.join()
print(kept >> 20)
"""


@pytest.mark.skipif(sys.platform != "linux", reason="macOS has no glibc")
def test_linux_does_not_charge_for_what_was_freed():
    """Else the answers after the first few would have no room that is there."""
    done = subprocess.run(
        [sys.executable, "-c", FREED], capture_output=True, text=True, timeout=120
    )
    assert done.returncode == 0, done.stderr
    assert int(done.stdout) < 32


OVERLOAD = """
import json, sys, threading
import mlx.core as mx
if {cpu}:
    mx.metal.is_available = lambda: False
    mx.set_default_device(mx.cpu)
from mlx_beam.engine import ContextTooLong, Engine, GenerationRequest
from mlx_beam.engine.memory import MemoryLimit, process_memory
from tests.test_valve import long_prompt, wide_llama

mx.random.seed(3)
model, room = wide_llama(), int(sys.argv[1])
# Linux charges for the code of MLX that is loaded with the first call: no load of ours.
with Engine(model, prefill_slice=256) as engine:
    list(engine.submit(GenerationRequest(long_prompt(300), max_tokens=3)))
start = process_memory().used
limit = MemoryLimit(start + room) if room else None
lengths = [50, 900, 300, 1500, 200, 900, 50, 1200, 600, 100]
ends = [None] * len(lengths)
with Engine(model, prefill_slice=256, decode_concurrency=4, memory_limit=limit) as engine:
    streams = [
        engine.submit(GenerationRequest(long_prompt(n, i), max_tokens=100 + 40 * i))
        for i, n in enumerate(lengths)
    ]
    for i, stream in enumerate(streams):
        try:
            ends[i] = [event.token for event in stream]
        except ContextTooLong as error:
            ends[i] = str(error)
    health = engine.health()
over = process_memory().peak - start
print(json.dumps(dict(ends=ends, took=over, limit=health["memory_limit"])))
"""


def overload(room):
    """A process of its own: the system keeps one highest value for each."""
    cpu = mx.default_device() == mx.cpu
    code = OVERLOAD.replace("{cpu}", str(cpu))
    done = subprocess.run(
        [sys.executable, "-c", code, str(room)],
        capture_output=True,
        text=True,
        timeout=300,
        cwd=Path(__file__).parent.parent,
    )
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout.splitlines()[-1])


def test_a_process_with_more_load_than_fits_stays_under_its_limit():
    """As the system counts it, at its highest moment, also inside a call. Without
    the limit the same load takes far more."""
    free, held = overload(0), overload(248 * MIB)
    # 895 MiB on an M5 Ultra, 447 and more on Linux in the CI (2027-01-02).
    assert free["took"] > 1.5 * 248 * MIB
    # Of the room 96 MiB stay free, and at most 25 of them were taken for a moment
    # (2026-12-24, M5 Ultra).
    assert held["took"] <= 248 * MIB
    assert held["limit"]["evicted"] > 0
    # Each of them fits alone: none ends without its text.
    refused = [end for end in held["ends"] if isinstance(end, str)]
    assert not refused and not held["limit"]["ended"], held["limit"]
    assert held["ends"] == free["ends"]


@pytest.fixture
def mlx_limit():
    """MLX's own limit is for the whole process: a start leaves it set."""
    before = mx.set_memory_limit(GIB)
    mx.set_memory_limit(before)
    yield before
    mx.set_memory_limit(before)


@pytest.mark.parametrize("terabytes", [1, 0], ids=["too large", "fits"])
def test_a_start_whose_weights_have_no_room_ends_before_they_are_read(
    terabytes, tmp_path, monkeypatch, caplog, mlx_limit
):
    import socket

    import mlx.nn as nn

    import mlx_beam._vendor.mlx_lm.utils as utils
    from mlx_beam import engine, modalities
    from mlx_beam.cli import main

    class Built(Exception):
        """The start came as far as the engine that serves."""

    real = engine.Engine

    def build(*args, **kwargs):
        if "memory_limit" in kwargs:
            raise Built(kwargs["memory_limit"])
        return real(*args, **kwargs)  # one for the limits of the model alone

    def load_model(*args, lazy, **kwargs):
        assert lazy  # the size of all is known before a byte is read
        model = nn.Module()
        model.weight = mx.zeros((1 + terabytes * 1023, 2**30 if terabytes else 1))
        return model, {}

    (tmp_path / "config.json").write_text(json.dumps(TINY_LLAMA))
    monkeypatch.setattr(utils, "load_tokenizer", lambda *a, **k: StubTokenizer())
    monkeypatch.setattr(utils, "load_model", load_model)
    monkeypatch.setattr(modalities, "load_frontend", lambda *a, **k: (None, None))
    monkeypatch.setattr(engine, "Engine", build)
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as free:
        free.bind(("127.0.0.1", 0))
        port = str(free.getsockname()[1])
    limit = process_memory().used + GIB
    argv = ["serve", "--model", str(tmp_path), "--port", port]
    argv += ["--max-memory-bytes", str(limit)]
    if terabytes:
        assert main(argv) == 3
        assert "--max-memory-bytes: the weights take 4096.00 GiB" in caplog.text
        assert mx.set_memory_limit(mlx_limit) == mlx_limit
        return
    with pytest.raises(Built) as built:
        main(argv)
    assert built.value.args[0].limit == limit

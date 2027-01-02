"""The prefill valve with injected memory readers: it learns bytes per
token from the peak of each call, cuts a call to the width that fits under
the ceiling, stalls below the narrowest, and lets everything through while
it knows nothing."""

import contextlib
import copy
import functools
import gc
import itertools
import sys
import threading
import time
import weakref

import mlx.core as mx
import pytest

from mlx_beam._vendor.mlx_lm.generate import BatchGenerator
from mlx_beam._vendor.mlx_lm.models.cache import make_prompt_cache
from mlx_beam.engine.core import memory_snapshot
from mlx_beam.engine.valve import GRID, MIN_WIDTH, PEAK, PrefillValve
from tests.test_engine import tiny_hybrid
from tests.test_quantized_kv import tiny_llama


class Memory:
    def __init__(self, active=1_000, peak=1_000, free=10_000, recommended=None, pool=0):
        self.active, self.peak, self.free, self.pool = active, peak, free, pool
        self.recommended = recommended
        self.given_back = self.outside = 0

    def valve(self, **options):
        ticks = iter(range(0, 10_000, 2))  # every reading is past the cache's TTL
        valve = PrefillValve(
            active=lambda: self.active,
            peak=lambda: self.peak,
            begin_peak=lambda: setattr(self, "peak", 0),
            pool=lambda: self.pool,
            give_back=self.give_back,
            free=lambda: self.free,
            recommended=self.recommended,
            clock=lambda: float(next(ticks)),
            outside=lambda: self.outside,
            **options,
        )
        valve.context = 0
        return valve

    def give_back(self):
        self.free, self.pool = self.free + self.pool, 0
        self.given_back += 1

    def call(self, valve, tokens, takes):
        """A prefill call that takes `takes` bytes over what is held."""
        assert valve.width(tokens) == tokens
        valve.begin(tokens)
        self.peak = self.active + takes
        valve.observe(tokens)


# So many tokens before a call that its own make the cache no longer: what it takes
# goes by its tokens alone.
LONG = 10**9


def test_learns_from_calls_that_move_the_peak_and_cuts_to_what_fits():
    mem = Memory(active=1_000, peak=1_000, free=100_000, recommended=None)
    v = mem.valve()
    # Nothing known: the call goes through as asked, and is measured.
    assert v.width(512) == 512
    v.begin(512)
    mem.peak = 1_000 + 512 * 10  # the call's transient: 10 bytes a token
    v.observe(512)
    assert v.bytes_per_token == 10 and v.samples == 1
    # A call that allocated nothing teaches nothing.
    assert v.width(128) == 128
    v.begin(128)
    v.observe(128)
    assert v.samples == 1
    # Ceiling = held + pool + free: room for 100_000 / 10 tokens, more than asked.
    assert v.width(2048) == 2048 and v.last_ceiling == 101_000
    # Less free memory: 3000 bytes of room may fit 300 tokens, on the grid 256. That
    # fewer tokens take less was not measured yet: the narrowest call shows it.
    mem.free = 3_000
    v.context = LONG
    assert v.width(2048) == MIN_WIDTH and v.shrunk_calls == 1
    v.begin(MIN_WIDTH)
    mem.peak = 1_000 + MIN_WIDTH * 10
    v.observe(MIN_WIDTH)
    assert v.width(2048) == 256 and v.shrunk_calls == 2
    # Below the narrowest width: stall.
    mem.free = 500
    assert v.width(2048) is None and v.stalled_calls == 1
    assert v.describe()["last_width"] is None
    # The recommended working set caps the ceiling too.
    mem.free = 1_000_000
    v.recommended = 1_000 + 640 * 10
    assert v.width(2048) == 640 // GRID * GRID


def test_what_is_held_beside_mlx_takes_room_but_is_no_price_of_a_token():
    mem = Memory(active=1_000, free=10**6, recommended=1_000 + 640 * 10)
    v = mem.valve()
    mem.outside = 128 * 10
    v.context = LONG
    mem.call(v, 512, takes=512 * 10)
    assert v.bytes_per_token == 10
    assert v.width(2048) == v.peek(2048) == 512
    with v.round():
        assert v.width(2048) == 512
    assert v.make_room([512 * 10]) == 1 and v.make_room([513 * 10]) == 0
    mem.outside = 0
    assert v.width(2048) == 640


def test_the_last_call_in_health_and_unknown_readers():
    # recommended=0: no device size known - on a Mac the default would read
    # the device's own working set and there would be a ceiling after all.
    mem = Memory(active=0, peak=0, free=None, recommended=0)
    v = mem.valve()
    v.begin(100)
    mem.peak = 1_000
    v.observe(100)
    v.begin(100)
    mem.peak = 3_000  # a bigger transient: 30 a token against 10 before
    v.observe(100)
    assert v.takes(100) == 3_000 and v.samples == 2
    assert v.describe()["last_call"] == {"tokens": 100, "estimated": 1000, "took": 3000}
    # No free reading and no recommended size: nothing to hold against.
    assert v.ceiling() is None and v.width(4096) == 4096
    assert MIN_WIDTH == GRID


def vm_stat(monkeypatch, **pages) -> None:
    """macOS counts these pages, in the form of /usr/bin/vm_stat."""
    from mlx_beam.engine import valve

    lines = ["Mach Virtual Memory Statistics: (page size of 16384 bytes)"]
    names = {"backed": "File-backed pages", "wired": "Pages wired down"}
    for name, count in pages.items():
        lines.append(f"{names.get(name, f'Pages {name}')}:".ljust(40) + f"{count}.")
    answer = valve.subprocess.CompletedProcess("vm_stat", 0, stdout="\n".join(lines))
    monkeypatch.setattr(valve.sys, "platform", "darwin")
    monkeypatch.setattr(valve.subprocess, "run", lambda *args, **kw: answer)


def test_the_free_memory_of_macos_is_what_it_can_give_at_once(monkeypatch):
    """Unused pages and those of files, in pages of the size it states. The file pages
    have the speculative ones in them."""
    from mlx_beam.engine import valve

    pages = {"active": 500, "inactive": 20, "speculative": 3, "wired": 400}
    vm_stat(monkeypatch, free=10, **pages, backed=30)
    assert valve.free_memory() == (10 + 30) * 16384


def test_a_mac_without_free_pages_has_no_room_for_a_call(monkeypatch):
    """The counts of a Mac right before it hung: 24.5 GiB were inactive."""
    from mlx_beam.engine import valve

    gib = 2**30
    vm_stat(monkeypatch, free=825, active=1602894, inactive=1602894, backed=193485)
    assert 2.9 * gib < valve.free_memory() < 3.0 * gib
    limits = {"active": lambda: 40 * gib, "pool": lambda: 0, "give_back": lambda: None}
    v = PrefillValve(recommended=90 * gib, **limits)
    v.bytes_per_token = 2 * 2**20
    # 8 GiB: they fitted beside what was taken for free.
    assert v.width(4096) < 4096 * 3 / 8
    vm_stat(monkeypatch, free=0, inactive=1602894, backed=0)
    assert valve.free_memory() == 0
    v = PrefillValve(recommended=90 * gib, **limits)
    v.bytes_per_token = 2 * 2**20
    assert v.width(4096) is None


GIB, MIB = 2**30, 2**20


@pytest.mark.parametrize("tail", [2, 8, 63, 64, 90, 130])
def test_narrow_calls_that_grow_a_cache_do_not_raise_the_price(tail):
    """25 follow-ups on a long conversation: of each only the last call teaches,
    the few tokens left of the prompt, and it takes the 700 MiB of a cache that
    grows. A new prompt still has room for a full call."""
    mem = Memory(active=20 * GIB, free=14 * GIB, recommended=0)
    v = mem.valve()
    v.context = LONG
    for _ in range(4):
        mem.call(v, 512, 512 * MIB)
    for _ in range(25):
        mem.call(v, tail, 700 * MIB)
    assert v.takes(512) <= 512 * MIB
    mem.free = 2600 * MIB
    assert v.width(512) == 512
    for _ in range(10):
        mem.call(v, 512, 512 * MIB)
    assert v.bytes_per_token == pytest.approx(MIB, rel=0.2)
    # A full call that does not fit is cut, once narrow ones showed that they take
    # less, and stalls below the narrowest.
    mem.free = 400 * MIB
    tried = 0
    while (width := v.width(512)) == MIN_WIDTH and tried < 8:
        mem.call(v, MIN_WIDTH, MIN_WIDTH * MIB)
        tried += 1
    assert tried and width in (320, 384)
    mem.free = 50 * MIB
    assert v.width(512) is None


def test_caches_are_put_together_only_where_they_fit():
    """Known without a price of a token. The pool counts as free, and goes back
    when the system has no room beside it."""
    mem = Memory(active=20 * GIB, free=GIB, recommended=0, pool=GIB)
    v = mem.valve()
    assert v.peek(512, beside=3 * GIB) is None and v.peek(512, beside=GIB) == 512
    assert v.make_room([GIB // 2] * 2) == 2 and mem.given_back == 0
    assert v.make_room([GIB // 2] * 9) == 4 and mem.given_back == 1
    assert v.make_room([3 * GIB, 1]) == 0
    v.bytes_per_token = 1.0 * MIB
    assert v.peek(512, beside=1500 * MIB) == 512 == v.peek(512)
    assert v.peek(512, beside=1900 * MIB) == 128
    assert v.peek(512, beside=2000 * MIB) is None


# What calls of GLM-4.7-Flash took: the tokens before the call, its width, MiB. MLX has
# no kernel for its attention and writes out a score for each pair (2026-12-25, M5 Ultra).
MEASURED = [
    *((0, 128, 147), (128, 128, 157), (256, 256, 312), (512, 2048, 1489)),
    *((2560, 4096, 4487), (6656, 4096, 6699), (10752, 8192, 22067)),
    *((18944, 256, 1519), (19200, 64, 1052), (19264, 512, 2552)),
    *((19776, 2048, 8324), (21824, 8192, 34452), (30016, 512, 3908)),
    *((30528, 64, 1340), (30592, 1024, 7504), (31616, 1024, 7107)),
    *((32640, 2048, 13106), (34688, 256, 2731), (34944, 2048, 13962)),
]


def glm_takes(tokens, end):
    """The same as a formula, within a quarter: bytes of a call that ends at `end`."""
    pairs = 1.423e-4 * tokens * end
    return int((137 + 0.0357 * end + 0.213 * tokens + pairs) * MIB)


def test_the_estimate_follows_the_context_as_measured_calls_do():
    """Before each call the valve knows those before it. The estimate is never more
    than 1 % short, for calls of up to 34 GiB."""
    mem = Memory(active=20 * GIB, free=900 * GIB, recommended=0)
    v, estimates = mem.valve(), []
    for context, width, took in MEASURED:
        v.context = context
        estimates.append(v.takes(width) / (took * MIB))
        mem.call(v, width, took * MIB)
    assert min(estimates[1:]) > 0.99


def test_a_call_behind_a_much_longer_context_takes_no_more_than_there_is():
    """Short chats, then a talk of 100,000 tokens from the prompt cache."""
    mem = Memory(active=20 * GIB, free=8 * GIB, recommended=0)
    v = mem.valve()
    for _ in range(6):
        mem.call(v, 300, glm_takes(300, 300))
    context = 100_000
    for _ in range(4):
        v.context = context
        width = v.width(4096)
        context += width
        took = glm_takes(width, context)
        assert took <= mem.free
        v.begin(width)
        mem.peak = mem.active + took
        v.observe(width)
    assert v.stalled_calls == 0


def read_512(mem, v, context, tokens, takes):
    """A prompt read in calls of 512 tokens behind `context`, and what is left of it."""
    for start in range(0, tokens, 512):
        width = min(512, tokens - start)
        v.context = context + start
        v.begin(width)
        mem.peak = mem.active + takes(width, v.context + width)
        v.observe(width)


def unpacks_all(tokens, end):
    """GLM-4.7-Flash with its attention in one call: each unpacks the whole cache, 256
    tokens as much as 512, 64 a third of that (2026-12-25, M5 Ultra)."""
    part = min(1.0, (tokens / 256) ** 0.74)
    return int((300 + 0.052 * end * part + 0.06 * tokens) * MIB)


def by_tokens(tokens, end):
    """A model that MLX has a kernel for: Qwen3.8 27B, nearly."""
    return int(0.6 * tokens * MIB)


def goes_on(mem, v, wanted, takes, calls):
    """The widths of the next `calls` calls of a prompt. Each has to fit, and none may
    be held up where the narrowest fits."""
    widths = []
    for _ in range(calls):
        width = v.width(wanted)
        if width is None:
            assert takes(MIN_WIDTH, v.context + MIN_WIDTH) > mem.free
            break
        took = takes(width, v.context + width)
        assert took <= mem.free
        v.begin(width)
        mem.peak = mem.active + took
        v.observe(width)
        v.context += width
        widths.append(width)
    return widths


@pytest.mark.parametrize("read", [512, 2048])
@pytest.mark.parametrize("first", [256, None])
@pytest.mark.parametrize(
    ("takes", "rooms"),
    [
        (glm_takes, (1.7, 2, 2.4, 3, 6)),
        (unpacks_all, (1.0, 1.5, 1.7, 2.4, 4)),
        (by_tokens, (0.05, 0.1, 0.2, 0.5, 1)),
    ],
)
def test_calls_of_256_after_wider_ones_fit(read, first, takes, rooms):
    """An answer begins, and the long prompt beside it goes on in calls of 256 tokens:
    all it had were wider ones, but for its first. With `first=None` not even that."""
    for room in rooms:
        mem = Memory(active=20 * GIB, free=900 * GIB, recommended=0)
        v = mem.valve()
        for width in (*[first] * bool(first), *[read] * (30_000 // read)):
            mem.call(v, width, takes(width, v.context + width))
            v.context += width
        mem.free = int(room * GIB)
        widths = goes_on(mem, v, 256, takes, 24)
        if takes(256, v.context) <= 0.5 * mem.free:
            assert widths[1:] == [256] * 23


def test_what_is_left_of_a_prompt_is_tried_before_it_is_held_up():
    """Behind 30,000 tokens only calls of 2048 were measured, and they took 1.2 GiB.
    The last 256 of the prompt take 154 MiB, and half a GiB is free."""
    mem = Memory(active=20 * GIB, free=900 * GIB, recommended=0)
    v = mem.valve()
    for _ in range(15):
        mem.call(v, 2048, by_tokens(2048, 0))
        v.context += 2048
    mem.free = GIB // 2
    assert goes_on(mem, v, 256, by_tokens, 3) == [64, 256, 256]
    # 64 tokens take 38 MiB, as they did.
    mem.free = 30 * MIB
    assert v.width(256) is None


def test_a_call_that_was_tried_and_did_not_fit_is_not_tried_again():
    """A call of 64 tokens took a little more than one of 512, so the wide one bounds
    it, and with 90 MiB free 64 tokens are tried on their share of that. They take 100
    MiB: now they wait for as much. A new prompt is tried."""
    mem = Memory(active=20 * GIB, free=900 * GIB, recommended=0)
    v = mem.valve()
    v.context = LONG
    mem.call(v, 64, 110 * MIB)
    mem.call(v, 512, 105 * MIB)
    mem.free = 90 * MIB
    assert v.width(256) == 64
    v.begin(64)
    mem.peak = mem.active + 100 * MIB
    v.observe(64)
    assert v.width(256) is None and not v.fits(64)
    mem.free = 101 * MIB
    assert v.width(256) == 64
    # The last few tokens of the prompt take their part of that.
    mem.free = 90 * MIB
    assert v.width(8) == 8
    v.context = 0
    assert v.width(256) == 64


def test_a_few_tokens_that_were_tried_do_not_hold_up_a_call_of_64():
    """Each call takes 300 MiB and little for a token. The last 8 tokens of a prompt
    run with 310 MiB free, and so do the first 64 of the next one."""
    mem = Memory(active=20 * GIB, free=900 * GIB, recommended=0)
    v = mem.valve()
    v.context = LONG
    mem.call(v, 512, 350 * MIB)
    mem.free = 310 * MIB
    mem.call(v, 8, 301 * MIB)
    assert v.width(512) == 64


def test_a_row_that_reads_on_alone_takes_more_than_two_together():
    """Two rows of 512 tokens write out half the scores of one with 1024 behind as much
    cache in all: each attends to its own. So their calls bound no call of one row."""

    def takes(rows, width, context):
        return glm_takes(rows * width, context + width) + int(
            0.0357 * (rows - 1) * (context + width) * MIB
        )

    mem = Memory(active=20 * GIB, free=900 * GIB, recommended=0)
    v, ratios = mem.valve(), []

    def call(rows, width, context):
        v.batch_rows, v.context = rows, rows * context
        took = takes(rows, width, context)
        ratios.append(v.takes(rows * width) / took)
        mem.call(v, rows * width, took)

    for context in range(0, 35_000, 512):
        call(2, 512, context)
    ratios.clear()
    for context in range(35_840, 70_000, 1024):
        call(1, 1024, context)
    assert min(ratios) >= 1 and max(ratios[1:]) < 1.5
    # Nor does what one took make the calls of two seem cheaper.
    ratios.clear()
    for context in range(35_328, 45_000, 512):
        call(2, 512, context)
    assert min(ratios) >= 1


def test_two_rows_are_tried_where_one_would_have_no_room():
    """64 tokens of one row took 2 GiB. Of two rows they can take half of that."""
    mem = Memory(active=20 * GIB, free=900 * GIB, recommended=0)
    v = mem.valve()
    v.context = LONG
    mem.call(v, 64, 2 * GIB)
    mem.free = 1200 * MIB
    assert v.width(256) is None
    v.batch_rows = 2
    assert v.width(256) == 64


def tiny_windows(window):
    """A small Gemma 4: 12 layers, two of three with a sliding window."""
    from mlx_beam._vendor.mlx_lm.models import gemma4_text
    from tests.test_engine import GEMMA4_SHARED, _tiny

    heads = dict(head_dim=256, global_head_dim=64, num_kv_shared_layers=0)
    layers = dict(num_hidden_layers=12, sliding_window=window)
    return _tiny(gemma4_text, **{**GEMMA4_SHARED, **heads, **layers})


def test_a_wide_call_leaves_no_more_than_the_window_in_the_cache():
    """MLX's own memory: the next call would let go of the rest while it runs, and so
    seem to take less than it does. That stood as the bound of wide calls."""
    from mlx_beam._vendor.mlx_lm.models.cache import BatchRotatingKVCache

    model, held = tiny_windows(512), []
    before = settled()
    gen = BatchGenerator(model, prefill_step_size=2048)
    gen.insert([long_prompt(9000)], max_tokens=[1])
    for width in (2048, 64, 2048, 256, 2048, 128, 2048):
        gen.prefill_slice = width
        gen.next()
        caches = gen._prompt_batch.prompt_cache
        # The GPU lets go of what the call worked with after its result is there.
        mx.synchronize(gen._stream)
        held.append((mx.get_active_memory() - before, sum(c.nbytes for c in caches)))
    windows = [c for c in caches if isinstance(c, BatchRotatingKVCache)]
    assert len(windows) == 8 and all(c.keys.shape[2] == 512 for c in windows)
    # In buffers of its own: a view would hold those of the whole call.
    assert [h for h in held if h[0] >= 1.1 * h[1] + MIB] == []
    gen.close()


@pytest.mark.parametrize("padding", [[0, 0], [3, 0]])
def test_a_window_without_what_is_beyond_it_goes_on_as_before(padding):
    """Its keys, values and masks are the same after calls of any width."""
    from mlx_beam._vendor.mlx_lm.models.cache import BatchRotatingKVCache

    mx.random.seed(3)
    one, other = (BatchRotatingKVCache(16, list(padding)) for _ in range(2))
    assert hasattr(one, "keep_window")  # cutting it is the fix
    for tokens in (5, 40, 3, 17, 1, 1, 24, 1, 16, 15, 2, 1):
        new = mx.random.normal((2, 2, tokens, 4))
        masks = [c.make_mask(tokens, return_array=True) for c in (one, other)]
        got = [c.update_and_fetch(new, 2 * new) for c in (one, other)]
        for a, b in zip([masks[0], *got[0]], [masks[1], *got[1]], strict=True):
            assert a.shape == b.shape and mx.array_equal(a, b)
        one.keep_window()
        assert one.keys.shape[2] <= 16
    assert mx.array_equal(one.offset, other.offset)
    assert all(
        mx.array_equal(
            one.extract(i).keys[..., -16:, :], other.extract(i).keys[..., -16:, :]
        )
        for i in range(2)
    )


def test_the_dearest_of_the_last_calls_counts():
    """The peak of the same call varies: the last was a cheap one."""
    mem = Memory(active=20 * GIB, free=900 * GIB, recommended=0)
    v = mem.valve()
    v.context = LONG
    for took in (900, 1000, 850, 800):
        mem.call(v, 512, took * MIB)
    assert v.takes(512) == 1000 * MIB
    for _ in range(2):
        mem.call(v, 512, 800 * MIB)
    assert v.takes(512) == 850 * MIB


def test_a_call_of_other_size_does_not_raise_the_estimate():
    """What is left of short prompts took 2 GiB, for the caches beside it that grew. A
    long prompt read in calls of 512 goes on as before."""
    mem = Memory(active=20 * GIB, free=900 * GIB, recommended=0)
    v = mem.valve()
    for context, tokens, took in ((8192, 512, 512), *[(300, 80, 2048)] * 8):
        v.context = context
        mem.call(v, tokens, took * MIB)
    v.context, mem.free = 8704, 700 * MIB
    assert v.width(512) == 512


def test_the_rows_of_a_call_count_with_all_their_cache():
    """Two prompts of 700 tokens in one call: each token is in the cache twice."""
    seen, valve = [], Told()
    valve.context, begin = None, valve.begin
    valve.batch_rows = None
    valve.begin = lambda n: (
        seen.append((valve.batch_rows, valve.context, n)) or begin(n)
    )
    gen = BatchGenerator(wide_llama(), prefill_valve=valve, prefill_slice=256)
    gen.insert([long_prompt(700, n) for n in range(2)], max_tokens=[1] * 2)
    while not gen.next()[1]:
        pass
    gen.close()
    assert seen == [(2, 0, 512), (2, 512, 512), (2, 1024, 374)]


@pytest.mark.parametrize("rounds", [20, 60, 80, 200])
def test_many_short_prompts_do_not_make_a_long_context_known(rounds):
    """100,000 tokens, short prompts, then the long talk goes on from the prompt cache:
    by then the calls behind it are forgotten, and so is that they were measured."""
    mem = Memory(active=20 * GIB, free=900 * GIB, recommended=0)
    v = mem.valve()
    read_512(mem, v, 0, 100_352, glm_takes)
    for n in range(rounds):
        read_512(mem, v, 0, (200, 500, 350)[n % 3], glm_takes)
    v.context, mem.free = 100_000, 8 * GIB
    width = v.width(512)
    assert width is not None and glm_takes(width, 100_000 + width) <= mem.free


@pytest.mark.parametrize("rounds", [20, 40, 60, 100, 200])
def test_many_short_prompts_do_not_hold_up_a_long_context(rounds):
    """Each call takes 300 MiB beside its tokens. What is left of a prompt has a high
    price behind the longest context of it, which looks like growth: that must not
    refuse a call behind 100,000 tokens that takes 332 MiB."""

    def takes(tokens, end):
        return 300 * MIB + tokens * MIB // 2

    mem = Memory(active=20 * GIB, free=900 * GIB, recommended=0)
    v = mem.valve()
    read_512(mem, v, 0, 100_352, takes)
    for n in range(rounds):
        read_512(mem, v, 0, (600, 712, 900)[n % 3], takes)
    v.context, mem.free, widths = 100_000, GIB, []
    for _ in range(6):
        widths.append(width := v.width(512))
        assert width is not None
        read_512(mem, v, v.context, width, takes)
        v.context += width
    assert widths[-1] >= 256


def test_an_image_block_runs_behind_an_unknown_context_only_where_it_fits():
    """It cannot be cut to a call that is measured first. By what the calls took so far
    it has to fit; that the context may cost more does not hold it up."""
    mem = Memory(active=20 * GIB, free=900 * GIB, recommended=0)
    v = mem.valve()
    for _ in range(6):
        mem.call(v, 512, 556 * MIB)
    v.context = 6000
    assert v.takes(1120) > 5 * GIB
    took = 1120 * 556 * MIB // 512
    mem.free = 200 * MIB
    assert not v.fits(1120)
    mem.free = took + MIB
    assert v.fits(1120)
    mem.free = took - MIB
    assert not v.fits(1120)


def test_a_shorter_context_is_no_reason_to_run_what_took_too_much():
    """A part of a call can cost the same behind any context. Behind 30,000 tokens an
    image block took 5 GiB: behind fewer it has to have as much, for it cannot be tried
    with a smaller call. 64 tokens can."""
    mem = Memory(active=20 * GIB, free=900 * GIB, recommended=0)
    v = mem.valve()
    v.context = 30_000
    mem.call(v, 64, 2 * GIB)
    mem.call(v, 1120, 5 * GIB)
    v.context, mem.free = 20_000, 1900 * MIB
    assert v.width(256) == 64
    mem.free = 5 * GIB - MIB
    for v.context in (28_000, 20_000, 3_000):
        assert not v.fits(1120)
    mem.free = 5 * GIB + MIB
    assert v.fits(1120)


@pytest.mark.parametrize("took", [300 * MIB, 800 * MIB])
def test_an_image_block_of_the_last_request_is_tried_before_it_is_refused(took):
    """64 tokens took nearly as much as all of the block: by their price it never ran,
    and was never measured. What it takes then decides from there on."""
    mem, is_last = Memory(active=20 * GIB, free=900 * GIB, recommended=0), False
    v = mem.valve(limit=lambda: mem.active + mem.free, is_last=lambda: is_last)
    mem.call(v, 64, 270 * MIB)
    mem.free = 700 * MIB
    assert not v.fits(266)
    is_last = True
    assert v.fits(266)
    v.begin(266)
    mem.peak = mem.active + took
    v.observe(266)
    assert v.fits(266) == (took < mem.free)
    is_last = False
    assert v.fits(266) == (took < mem.free)


@pytest.mark.parametrize("most, rows", [(13, 1), (14, 2)])
def test_prompts_that_begin_together_need_room_for_the_caches_of_all(most, rows):
    """They have none yet: what one takes is known from the warm-up, under a limit."""
    valve = Told()
    valve.most = most
    gen = BatchGenerator(tiny_llama(), prefill_valve=valve)
    gen.row_bytes = 7
    gen.insert([long_prompt(200), long_prompt(200, 1)], max_tokens=[1, 1])
    gen.next()
    assert len(gen._prompt_batch.uids) == rows
    gen.close()


def test_under_a_limit_the_warm_up_shows_what_the_first_call_takes():
    """It read 64 tokens and the last one: nobody has to try that again without room."""
    mem, is_last = Memory(active=20 * GIB, free=900 * GIB, recommended=0), False
    v = mem.valve(limit=lambda: mem.active + mem.free, is_last=lambda: is_last)
    v.begin_warm_up()
    mem.peak = mem.active + 272 * MIB
    assert v.end_warm_up(64) == 272 * MIB
    mem.free = 271 * MIB
    assert v.width(500) is None and v.needs(64) == 272 * MIB
    mem.free = 280 * MIB
    assert v.width(500) == 64 and not v.fits(266)
    is_last = True
    assert v.fits(266)


def test_what_the_last_block_waits_for_is_what_it_runs_with():
    """The engine asks for that before it refuses the request or waits for others."""
    mem = Memory(active=20 * GIB, free=900 * GIB, recommended=0)
    v = mem.valve(limit=lambda: mem.active + mem.free, is_last=lambda: True)
    mem.call(v, 64, 273 * MIB)
    for mem.free in (1500 * MIB, 600 * MIB, 273 * MIB, 272 * MIB):
        assert v.fits(266) == (v.needs_whole(266) <= mem.free)
    assert v.needs_whole(266) == 273 * MIB


def gemma_takes(tokens, end):
    """Heads of 512 on this GPU: a call of fewer than 2,017 tokens keeps the scores of 16
    heads, and some 3.4 times their size in all."""
    scores = 0 if tokens >= 2017 else int(3.4 * 16 * 2) * tokens * end
    return 300 * MIB + tokens * MIB // 3 + 16 * 1024 * end + scores


def read(mem, v, context, widths, takes):
    """Reads a prompt from `context` on as the valve lets it: the widths it gave."""
    given = []
    for wanted in widths:
        v.context = context
        given.append(width := v.width(wanted))
        v.begin(width)
        mem.peak = mem.active + takes(width, context + width)
        v.observe(width)
        context += width
    return given


@pytest.mark.parametrize("room, most", [(3, 256), (5, 576), (8, 960)])
def test_a_wide_call_that_took_little_says_nothing_about_a_narrower_one(room, most):
    """Each call is somewhat narrower than the last, as the model reads slower behind more
    tokens. The first below 2,017 takes a multiple."""
    gave_up = []
    mem = Memory(active=20 * GIB, free=900 * GIB, recommended=0)
    v = mem.valve(
        limit=lambda: mem.active + mem.free,
        relieve=lambda: gave_up.append(1),
        small=256,
    )
    read(mem, v, 0, [64, *[2600] * 17, 2200, 2100, 2040, 2020], gemma_takes)
    context = v.context + 2020
    mem.free = room * GIB
    for wanted in range(2000, 1700, -20):
        (width,) = read(mem, v, context, [wanted], gemma_takes)
        context += width
        assert gemma_takes(width, context) <= mem.free
    # It was held back for a few calls, and nothing was given up for that.
    assert width >= most and not gave_up


@pytest.mark.parametrize("rows", [2, 3, 5, 6, 7])
def test_a_call_of_many_rows_that_was_held_back_shows_what_the_next_takes(rows):
    """64 tokens over three rows are 63: fewer than what counts as a price."""
    mem = Memory(active=20 * GIB, free=900 * GIB, recommended=0)
    v, widths = mem.valve(limit=lambda: mem.active + mem.free), []
    v.batch_rows, context = rows, 0
    for wanted in (2048, 2048, 1500, 1400, 1300, 1200, 1100):
        v.context = context * rows
        width = v.width(wanted * rows) // rows
        v.begin(width * rows)
        mem.peak = mem.active + 300 * MIB + width * rows * MIB // 2
        v.observe(width * rows)
        context += width
        widths.append(width)
    # Nothing was known, then no call so narrow, and from then on that one was.
    assert widths == [2048, 2048, 64 // rows, 1400, 1300, 1200, 1100]


@pytest.mark.parametrize("beside", [0, GIB])
def test_rows_that_ask_together_get_the_same_answer(beside):
    """Two images at once: the scheduler peeks for both, and lets one wait."""
    mem = Memory(active=20 * GIB, free=900 * GIB, recommended=0)
    v = mem.valve(limit=lambda: mem.active + mem.free)
    read(mem, v, 0, [64, *[2600] * 18, 100], gemma_takes)
    v.batch_rows, v.context, mem.free = 2, 2 * v.context, 6 * GIB + beside
    assert v.peek(532, beside) < 532
    mem.free = 30 * GIB + beside
    assert v.peek(532, beside) == 532


def test_with_room_enough_a_narrower_call_is_held_back_once():
    """What 64 tokens take behind this context shows the rest."""
    mem = Memory(active=20 * GIB, free=900 * GIB, recommended=0)
    v = mem.valve(limit=lambda: mem.active + mem.free)
    plain = lambda tokens, end: 300 * MIB + tokens * MIB // 2  # noqa: E731
    read(mem, v, 0, [64, *[2600] * 18], plain)
    mem.free = 30 * GIB
    assert read(mem, v, 48_000, [1000, 1000, 900, 1500, 300], plain) == [
        64,
        *[1000, 900, 1500, 300],
    ]


def test_nobody_joins_where_not_even_a_narrow_call_has_room():
    """64 tokens of two rows need 128 MiB by the call that was measured. Two tokens and
    the caches of both rows would fit into what is free: that lets nobody in."""
    mem = Memory(active=20 * GIB, free=900 * GIB, recommended=0)
    valve = mem.valve()
    mem.call(valve, 512, 2 * GIB)
    valve.observe = lambda tokens: None
    gen = BatchGenerator(wide_llama(), prefill_valve=valve, prefill_batch_size=2)
    gen.insert([long_prompt(1500)], max_tokens=[1])
    gen.next()
    # The caches of both take 65 MiB and a layer.
    mem.free = 110 * MIB
    gen.insert([long_prompt(500, 1)], max_tokens=[1])
    gen.next()
    assert len(gen._prompt_batch) == 1 and len(gen._unprocessed_sequences) == 1
    gen.close()


def follow_up(model, tokens, cached):
    """What `insert_segments` takes for a prompt with `cached` tokens in a cache."""
    cache = make_prompt_cache(model)
    model(mx.array([tokens[:cached]]), cache=cache)
    mx.eval([c.state for c in cache])
    segments = [part for part in (tokens[cached:-1], tokens[-1:]) if part]
    return segments, cache, tokens[:cached]


def test_a_row_that_is_read_counts_for_no_call():
    """A follow-up of 900 tokens that is all in the prompt cache comes in with a new
    prompt: the call reads the new one alone, behind no context. Alone it reads none."""
    model, seen, valve = wide_llama(), [], Told()
    valve.takes = lambda tokens: (
        seen.append((tokens, valve.context, valve.batch_rows)) or 0
    )
    valve.context, valve.batch_rows = LONG, 7  # of an earlier call
    hit = follow_up(model, long_prompt(901), 900)
    new = [long_prompt(300, 1), long_prompt(301, 1)[-1:]], None, []
    for coming, want in (([hit], (0, 0)), ([hit, new], (256, 0))):
        gen = BatchGenerator(model, prefill_valve=valve, prefill_slice=256)
        segments, caches, tokens = (list(part) for part in zip(*coming, strict=True))
        gen.insert_segments(
            segments, [2] * len(coming), caches=caches, all_tokens=tokens
        )
        gen.next()
        gen.close()
        assert seen and {asked[:2] for asked in seen} == {want}
        assert all(rows == 1 for *_, rows in seen)
        seen.clear()
    mem = Memory(active=20 * GIB, free=900 * GIB, recommended=0)
    valve = mem.valve()
    mem.call(valve, 512, GIB)
    assert valve.takes(0) == 0 < valve.takes(1)


@pytest.mark.parametrize("room, waits", [(0.5, 1), (4, 0)])
def test_rows_that_are_read_come_in_together_where_their_copy_has_room(room, waits):
    """Two follow-ups that are all in the prompt cache: no call reads them, but both lie
    in one buffer a layer from then on."""
    mem = Memory(active=20 * GIB, free=900 * GIB, recommended=0)
    valve, model = mem.valve(), wide_llama()
    mem.call(valve, 512, MIB)
    gen = BatchGenerator(model, prefill_valve=valve, prefill_batch_size=2)
    hits = [follow_up(model, long_prompt(901, i), 900) for i in range(2)]
    mem.free = int(room * sum(c.nbytes for _, cache, _ in hits for c in cache))
    segments, caches, tokens = (list(part) for part in zip(*hits, strict=True))
    gen.insert_segments(segments, [1, 1], caches=caches, all_tokens=tokens)
    gen.next()
    assert len(gen._unprocessed_sequences) == waits
    gen.close()


def test_buffers_that_are_made_anew_do_not_grow_in_the_call(monkeypatch):
    """A follow-up with 976 tokens in buffers without room, 208 behind a whole step. A
    call would make them longer, but those of a prompt that comes in are made anew,
    with room for the call: the valve is asked for a call that needs no more."""

    class Full(Told):
        def peek(self, wanted, beside=0):
            return None if self.grows(wanted) else wanted

    generate, model = sys.modules[BatchGenerator.__module__], wide_llama()
    given, own, valve = [], generate._own_buffers, Full()
    monkeypatch.setattr(
        generate, "_own_buffers", lambda c, n: own(c, n) or given.append(n)
    )
    for others in ([], [long_prompt(700, 1)]):
        gen = BatchGenerator(model, prefill_valve=valve, prefill_slice=200)
        if others:
            gen.insert(others, max_tokens=[1])
            for _ in range(2):
                gen.next()
        segments, cache, tokens = follow_up(model, long_prompt(1500), 976)
        given.clear()
        gen.insert_segments([segments], [1], caches=[cache], all_tokens=[tokens])
        gen.next()
        assert len(gen._prompt_batch) == 1 + len(others) and set(given) == {200}
        gen.close()


def test_the_copy_of_caches_is_weighed_with_the_rows_that_read():
    """Two rows come in, and one of them is all in the prompt cache: the call beside the
    copy is that of the other row, for whose tokens the buffers have room."""
    model, seen, valve = wide_llama(), [], Told()
    valve.takes = lambda tokens: seen.append((tokens, valve.grows(tokens))) or 0
    hit = follow_up(model, long_prompt(901), 900)
    new = follow_up(model, long_prompt(1200, 1), 300)
    gen = BatchGenerator(model, prefill_valve=valve, prefill_slice=256)
    segments, caches, tokens = (list(part) for part in zip(hit, new, strict=True))
    gen.insert_segments(segments, [2, 2], caches=caches, all_tokens=tokens)
    gen.next()
    gen.close()
    assert seen and set(seen) == {(256, 0)}


def test_the_copy_of_caches_is_weighed_with_the_buffers_as_they_are():
    """A follow-up comes in where nothing fits: its buffers have room for 64 tokens, and
    their copy waits. The wider call that fits later makes them longer again."""

    class Later(Told):
        has_room = False

        def peek(self, wanted, beside=0):
            return wanted if self.has_room else None

        def make_room(self, sizes):
            return len(sizes) if self.has_room else 0

    model, seen, valve = wide_llama(), [], Later()
    valve.takes = lambda tokens: seen.append((tokens, valve.grows(tokens))) or 0
    segments, cache, tokens = follow_up(model, long_prompt(1500), 900)
    gen = BatchGenerator(model, prefill_valve=valve, prefill_slice=256)
    gen.insert_segments([segments], [1], caches=[cache], all_tokens=[tokens])
    gen.next()
    assert gen.rows_waiting and not valve.calls
    valve.has_room = True
    gen.next()
    gen.close()
    (none, _), (wide, grows) = seen
    assert (none, wide) == (0, 256) and grows > 0


def test_the_buffers_of_a_follow_up_are_no_longer_than_the_call_that_fits():
    """Its cache of 64 MiB is copied into buffers with room for the next call. One of
    all 3,000 tokens that are left has no room, and buffers of 160 MiB have none
    either; shorter ones do, and the call is cut."""
    model, tokens = wide_llama(), long_prompt(5001)
    cache = make_prompt_cache(model)
    model(mx.array([tokens[:2000]]), cache=cache)
    mx.eval([c.state for c in cache])
    valve = limited(120 * MIB)
    valve.bytes_per_token, valve.observe = 100 * 1024, lambda tokens: None
    gen = BatchGenerator(
        model, prefill_valve=valve, prefill_slice=3000, prefill_step_size=3000
    )
    rest = [tokens[2000:-1], tokens[-1:]]
    gen.insert_segments([rest], [1], caches=[cache], all_tokens=[tokens[:2000]])
    for _ in range(3):
        gen.next()
    assert gen.stalled_calls == 0 and len(gen._prompt_batch.tokens[0]) > 2000
    gen.close()


def test_an_unknown_context_holds_no_call_up():
    """Behind it a token may take no more than before: the first call there runs as
    narrow as it can be, is measured, and the next one is wide."""
    mem = Memory(active=20 * GIB, free=GIB, recommended=0)
    v = mem.valve()
    for _ in range(6):
        mem.call(v, 300, 300 * MIB)
    v.context = 100_000
    assert v.peek(4096) == v.width(4096) == MIN_WIDTH
    v.begin(MIN_WIDTH)
    mem.peak = mem.active + MIN_WIDTH * MIB
    v.observe(MIN_WIDTH)
    v.context += MIN_WIDTH
    assert v.width(4096) == 960 and v.stalled_calls == 0


def test_little_room_does_not_keep_calls_narrow_after_dear_wide_ones():
    """Wide calls took 8 GiB. Of the next prompt, behind 8,192 tokens, a call takes 300
    MiB and half a MiB a token. With 900 MiB free about 1,200 tokens fit, and after a
    few calls more than a third of that is read."""
    mem = Memory(active=20 * GIB, free=900 * GIB, recommended=0)
    v = mem.valve()
    for tokens, took in ((256, 428 * MIB), *[(4096, 8 * GIB)] * 4):
        mem.call(v, tokens, took)
    mem.free, v.context, widths = 900 * MIB, 8192, []
    for _ in range(12):
        widths.append(width := v.width(4096))
        v.begin(width)
        mem.peak = mem.active + 300 * MIB + width * MIB // 2
        v.observe(width)
        v.context += width
        assert mem.peak - mem.active <= mem.free
    assert min(widths[4:]) >= 400 and max(widths) >= 800


def new_buffers(caches, before):
    """What the buffers of `caches` take new since `before`: all that got longer, and
    the old one of the largest layer beside its copy."""
    after = [c.nbytes for c in caches]
    grew = [old for old, new in zip(before, after, strict=True) if new > old]
    return sum(after) - sum(before) + max(grew, default=0)


@pytest.mark.parametrize("step", [64, 100, 512])
def test_the_estimate_has_the_old_and_the_new_buffer_of_a_cache_that_grows(step):
    """A buffer gets 256 tokens longer at a time, so of narrow calls only some take
    one, and each of the others takes far less. 128 KiB of cache a token. Beside the
    buffers a call takes 4 MiB here: what MLX holds of the old ones varies."""
    calls = []
    valve = PrefillValve(
        active=lambda: 0,
        peak=lambda: calls[-1][2],
        begin_peak=lambda: None,
        pool=lambda: 0,
        free=lambda: 64 * GIB,
        recommended=0,
    )
    begin, observe = valve.begin, valve.observe

    def watched(tokens):
        caches = gen._prompt_batch.prompt_cache
        calls.append([valve.takes(tokens), [c.nbytes for c in caches], caches])
        begin(tokens)

    def measured(tokens):
        estimate, before, caches = calls[-1]
        new = new_buffers(caches, before)
        calls[-1] = estimate, new, new + 4 * MIB
        observe(tokens)

    valve.begin, valve.observe = watched, measured
    model = wide_llama(head_dim=256)
    gen = BatchGenerator(model, prefill_valve=valve, prefill_slice=step)
    gen.insert([long_prompt(2000)], max_tokens=[1])
    while not gen.next()[1]:
        pass
    gen.close()
    assert len(calls) == -(-1999 // step)
    grown = [estimate / new for estimate, new, _ in calls[1:] if new]
    assert grown and min(grown) >= 1
    ratios = [estimate / took for estimate, _, took in calls[1:]]
    assert min(ratios) >= 1 and sorted(ratios)[len(ratios) // 2] < 2, ratios


def cache_of(kind, tokens, gone=0):
    """Two rows of a cache with `tokens` tokens, of which the last `gone` go again and
    leave their room."""
    from mlx_beam._vendor.mlx_lm.models import cache as caches
    from mlx_beam.engine.kv_batch import BatchQuantizedKVCache

    made = {
        "plain": lambda: caches.BatchKVCache([0, 0]),
        "quantized": lambda: BatchQuantizedKVCache([0, 0]),
        "in a list": lambda: caches.CacheList(
            caches.BatchKVCache([0, 0]), caches.ArraysCache(2)
        ),
        "window": lambda: caches.BatchRotatingKVCache(4096, [0, 0]),
    }[kind]()
    write(made, tokens)
    if gone:
        getattr(made, "caches", [made])[0].trim(gone)
    return made


def write(cache, tokens):
    leaf = getattr(cache, "caches", [cache])[0]
    leaf.update_and_fetch(*[mx.zeros((2, 4, tokens, 64), mx.bfloat16)] * 2)


@pytest.mark.parametrize("kind", ["plain", "quantized", "in a list", "window"])
def test_the_growth_is_what_the_caches_do(kind):
    """Behind a whole step, within one and with room left: nothing is computed."""
    generate = sys.modules[BatchGenerator.__module__]
    assert hasattr(generate, "_growth")  # reckoning it is the fix
    seen = set()
    for had, gone in ((40, 0), (256, 0), (300, 0), (512, 0), (512, 256), (512, 90)):
        for tokens in (1, 63, 212, 213, 256, 257, 700):
            caches = [cache_of(kind, had, gone) for _ in range(3)]
            before = [c.nbytes for c in caches]
            reckoned = generate._growth(caches, 2)(2 * tokens)
            for cache in caches:
                write(cache, tokens)
            # A window is made anew in each call, which the valve learns.
            took = 0 if kind == "window" else new_buffers(caches, before)
            assert reckoned == took, (had, gone, tokens)
            seen.add(took > 0)
    assert seen == ({False} if kind == "window" else {False, True})


def test_what_a_cache_grew_by_is_no_price_of_a_token():
    """The buffers took 700 MiB of the 764 of a call. The next one needs none, the
    one after that needs them again: they have to fit, also for 64 tokens."""
    mem = Memory(active=20 * GIB, free=900 * GIB, recommended=0)
    v = mem.valve()
    v.context, v.grows = LONG, lambda tokens: 700 * MIB
    mem.call(v, 64, 764 * MIB)
    assert v.takes(64) == 764 * MIB
    v.grows = lambda tokens: 0
    assert v.takes(64) == 64 * MIB
    v.grows = lambda tokens: 700 * MIB if tokens > 128 else 0
    mem.free = 600 * MIB
    assert v.width(512) == 128
    v.grows = lambda tokens: 700 * MIB
    assert v.width(512) is None
    # A call that gives memory back while it runs seems to take no more than the
    # buffers. It is no cheaper for that, and the buffers are not counted twice.
    mem.free = 900 * GIB
    for took in (702, 650, 700):
        v.grows = lambda tokens: 700 * MIB
        mem.call(v, 64, took * MIB)
        v.grows = lambda tokens: 0
        assert v.takes(64) == 64 * MIB
    # Without buffers that grow a call is as cheap as it was, after a few of them.
    for _ in range(4):
        mem.call(v, 64, 2 * MIB)
    assert v.takes(64) == 2 * MIB
    for _ in range(4):
        mem.call(v, 64, 64 * MIB)
    # Nor do many of them make it cheap: each counts as half of its like at the least.
    v.grows = lambda tokens: 700 * MIB
    for _ in range(4):
        mem.call(v, 64, 702 * MIB)
    v.grows = lambda tokens: 0
    assert v.takes(64) >= 16 * MIB


def test_a_wide_call_counts_as_measured_where_it_takes_no_more_than_a_narrow_one():
    """Each call takes 64 MiB and its buffers 700. By its share of the call of 64 tokens
    one of 512 would take 512 MiB, and half of that is no floor for it."""
    mem = Memory(active=20 * GIB, free=900 * GIB, recommended=0)
    v = mem.valve()
    v.context, v.grows = LONG, lambda tokens: 700 * MIB
    for tokens in (64, 512):
        mem.call(v, tokens, 764 * MIB)
    assert v.takes(512) == 764 * MIB


def test_what_a_cache_grows_by_counts_before_anything_is_measured():
    """Nothing is known, or only a guess from the warm-up: the buffers are certain."""
    mem = Memory(active=20 * GIB, free=500 * MIB, recommended=0)
    v = mem.valve()
    v.grows = lambda tokens: 700 * MIB if tokens > 128 else 100 * MIB
    for _ in range(2):
        mem.free = 500 * MIB
        assert v.peek(512) == v.width(512) <= 128 and not v.fits(300)
        mem.free = 90 * MIB
        assert v.peek(512) is v.width(512) is None and not v.fits(100)
        mem.free = 14 * GIB
        v.grows, grows = lambda tokens: 0, v.grows
        mem.call(v, 4, 100 * MIB)  # the warm-up
        v.grows = grows
    assert v.samples == 0


def test_prompts_that_come_in_get_buffers_with_room_for_the_next_call():
    """Their size is asked for beside the call, so it does not grow in it as well."""
    asked, valve = [], Told()
    valve.grows, peek = lambda tokens: -1, valve.peek

    def seen(tokens, beside=0):
        if beside:  # whether they may come in, with what is copied for them
            asked.append((len(gen._prompt_batch), valve.grows(tokens)))
        return peek(tokens, beside)

    valve.peek = seen
    gen = BatchGenerator(
        wide_llama(), prefill_valve=valve, prefill_slice=256, prefill_batch_size=2
    )
    gen.insert([long_prompt(1500)], max_tokens=[1])
    for _ in range(2):
        gen.next()
    assert valve.grows(256) > 0
    asked.clear()
    gen.insert([long_prompt(900, 1)], max_tokens=[1])
    gen.next()
    gen.close()
    assert (1, 0) in asked and all(grows == 0 for _, grows in asked)


def test_the_valve_hears_how_many_tokens_lie_before_a_call():
    contexts, valve = [], Told()
    valve.context, begin = None, valve.begin
    valve.begin = lambda n: contexts.append((valve.context, n)) or begin(n)
    gen = BatchGenerator(wide_llama(), prefill_valve=valve, prefill_slice=256)
    gen.insert([long_prompt(700)], max_tokens=[1])
    while not gen.next()[1]:
        pass
    gen.close()
    assert contexts == [(0, 256), (256, 256), (512, 187)]


def test_a_prompt_is_cut_further_while_the_room_shrinks():
    """Two long prompts were read together, 1024 tokens a call. One alone goes on:
    the first call that may not fit is the narrowest and is measured, and then they
    are ever narrower, down to the narrowest that fits."""
    mem = Memory(active=20 * GIB, free=64 * GIB, recommended=0)
    v = mem.valve()
    v.context = LONG
    for _ in range(4):
        mem.call(v, 1024, 2 * GIB)
    widths = []
    for free in (1100, 1000, 900, 700, 500, 300, 140):
        mem.free = free * MIB
        widths.append(width := v.width(512))
        v.begin(width)
        mem.peak = mem.active + width * 2 * MIB
        v.observe(width)
    assert widths == [64, 448, 448, 320, 192, 128, 64]


def test_a_call_below_the_narrowest_width_gives_a_guess():
    """The warm-up reads four tokens, the first follow-up after a start can end
    with two. A token takes no more than that: until a wider call was measured
    it cuts one short that may not fit, and holds up none."""
    mem = Memory(active=20 * GIB, free=14 * GIB, recommended=0)
    v = mem.valve()
    mem.call(v, 4, 100 * MIB)
    mem.call(v, 2, 5 * GIB)
    # Into a buffer that is there already: a new prompt takes more a token.
    mem.call(v, 8, MIB)
    assert v.bytes_per_token == 25 * MIB and v.samples == 0
    assert v.width(512) == 512
    for free, width in ((GIB * 5, 192), (GIB, 64), (MIB, 64)):
        mem.free = free
        assert v.width(512) == v.peek(512) == width
        assert v.width(20) == 20
    assert v.stalled_calls == 0
    # Rows that would join bring caches of a known size.
    assert v.peek(64, beside=2 * MIB) is None
    mem.free = 200 * MIB
    v.context = LONG
    mem.call(v, 64, 64 * MIB)
    assert v.bytes_per_token == MIB and v.width(512) == 192
    mem.call(v, 2, 5 * GIB)
    assert v.bytes_per_token == MIB


@pytest.mark.parametrize("in_pool", [50 * MIB, 0])
def test_a_guess_lets_no_call_through_where_there_is_no_room_at_all(in_pool):
    """By the last reading everything is taken. The pool goes back and the free
    memory is read again first; with none left even then no price would help."""
    mem = Memory(active=20 * GIB, free=14 * GIB, recommended=0)
    v = mem.valve()
    mem.call(v, 4, 100 * MIB)
    v._clock, v._total_cached = lambda: 10.0, (10.0, 20 * GIB)
    mem.free, mem.pool = 0, in_pool
    assert v.width(512) == (64 if in_pool else None)
    assert mem.given_back == bool(in_pool) and v.stalled_calls == (not in_pool)
    assert v.fits(280) == bool(in_pool)


@pytest.mark.parametrize("rows", range(1, 9))
def test_a_call_cut_on_a_guess_is_measured_however_many_rows_share_it(rows):
    """3 rows read 63 tokens of a call that was cut to 64. What it took is the
    price of a token, and a call that does not fit by that stalls."""
    held, room, calls = 0, 300, []
    valve = PrefillValve(
        active=lambda: held,
        peak=lambda: held + 200 + calls[-1],
        begin_peak=lambda: None,
        pool=lambda: 0,
        give_back=lambda: None,
        free=lambda: room - held,
        recommended=0,
    )
    begin = valve.begin
    valve.begin = lambda tokens: calls.append(tokens) or begin(tokens)
    valve.begin(3)  # the warm-up
    valve.observe(3)
    assert valve.samples == 0 and valve.width(512) == MIN_WIDTH
    calls.clear()
    gen = BatchGenerator(tiny_llama(), prefill_valve=valve, prefill_batch_size=8)
    gen.insert([long_prompt(300, n) for n in range(rows)], max_tokens=[1] * rows)
    for _ in range(4):
        gen.next()
        held = sum(map(len, gen._prompt_batch.tokens))
    gen.close()
    assert calls == [MIN_WIDTH // rows * rows] and valve.samples == 1
    assert gen.stalled_calls == 3


def test_a_short_call_let_through_on_a_guess_is_the_first_measured():
    """20 tokens do not fit by the guess and are not cut either. A call that fits by
    it stays a guess, and so does one of which most rows wait at an image block."""
    mem = Memory(active=20 * GIB, free=14 * GIB, recommended=0)
    v = mem.valve()
    mem.call(v, 4, 100 * MIB)
    mem.call(v, 20, 40 * MIB)
    mem.free = 100 * MIB
    assert v.width(512) == 64
    v.begin(16)
    mem.peak = mem.active + 40 * MIB
    v.observe(16)
    assert v.samples == 0 and v.bytes_per_token == 25 * MIB
    mem.call(v, 20, 40 * MIB)
    assert v.samples == 1 and v.bytes_per_token == 2 * MIB


def test_a_short_image_block_let_through_on_a_guess_is_the_first_measured():
    """It is asked for whole (`fits`), after the round got its width."""
    mem = Memory(active=20 * GIB, free=14 * GIB, recommended=0)
    v = mem.valve()
    mem.call(v, 4, 100 * MIB)
    mem.free = 100 * MIB
    assert v.width(2) == 2 and v.fits(20)
    v.begin(20)
    mem.peak = mem.active + 40 * MIB
    v.observe(20)
    assert v.samples == 1 and v.bytes_per_token == 2 * MIB


@pytest.mark.parametrize("prefill_slice", [1, 2, 3, 512])
def test_the_warm_up_is_a_guess_and_never_waits_for_memory(prefill_slice):
    """The model alone fills the device. A narrow slice reads the few tokens of the
    warm-up in several calls, each as wide as any call will be."""
    from mlx_beam.engine import Engine, EngineDead

    gc.collect()
    engine, failure = Engine(tiny_llama(), prefill_slice=prefill_slice), None
    engine.prefill_valve.recommended = 1
    try:
        engine.start(timeout=20)
    except EngineDead as dead:
        failure = str(dead)
    finally:
        engine.stop()
    assert failure is None
    valve = engine.prefill_valve
    assert valve._is_guess and valve.samples == 0 and valve.bytes_per_token > 0


def test_a_call_without_tokens_teaches_nothing():
    mem = Memory(active=20 * GIB, free=14 * GIB, recommended=0)
    v = mem.valve()
    for tokens in (-1, 0):
        v.begin(tokens)
        mem.peak = mem.active + MIB
        v.observe(tokens)
        assert v.bytes_per_token is None


def test_the_first_long_prompt_is_read_with_a_guess_from_the_warm_up():
    """MLX's own memory: nothing else is known then."""
    from mlx_beam.engine import Engine, GenerationRequest

    widths = []
    # An engine that ended before, collected during the warm-up, leaves no price.
    gc.collect()
    with Engine(wide_llama()) as engine:
        valve = engine.prefill_valve
        assert valve.samples == 0 and (valve.bytes_per_token or 0) > MIB / 64
        valve._free, valve._total_cached = lambda: MIB, (float("-inf"), None)
        valve._pool, begin = lambda: 0, valve.begin
        valve.begin = lambda tokens: widths.append(tokens) or begin(tokens)
        # The memory is given back once it is known what a token takes.
        observe = valve.observe

        def learn(tokens):
            observe(tokens)
            valve._free = lambda: GIB

        valve.observe = learn
        answer = engine.submit(GenerationRequest(long_prompt(1200), max_tokens=2))
        assert len(list(answer)) == 2
        assert engine.health()["prefill_valve"]["refused"] == 0
    assert widths[0] == 64 and max(widths) == 512


def test_a_call_after_a_higher_peak_is_measured_too():
    """Every call has a peak of its own."""
    mem = Memory(active=20 * GIB, free=14 * GIB, recommended=0)
    v = mem.valve()
    mem.call(v, 512, 1024 * MIB)
    mem.call(v, 512, 512 * MIB)
    last = v.describe().get("last_call")
    assert v.samples == 2 and last and last["took"] == 512 * MIB


class Stalled:
    """A valve that never finds room: every width is None."""

    stalled_calls = 0
    shrunk_calls = 0
    last_width = None
    last_ceiling = 0
    recommended = 0
    bytes_per_token = 1.0
    samples = 0
    grows = staticmethod(lambda tokens: -1)  # until the scheduler says it

    def width(self, wanted):
        self.stalled_calls += 1
        return None

    def peek(self, wanted, beside=0):
        return None

    def fits(self, tokens):
        return False

    def takes(self, tokens):
        return tokens

    def make_room(self, sizes):
        return len(sizes)

    def has_way(self, tokens):
        return True

    def begin(self, tokens):
        pass

    def observe(self, tokens):
        pass

    def describe(self):
        return {}

    def reading(self):
        return "nothing free"

    def round(self):
        return contextlib.nullcontext()  # no memory to read


class Told(Stalled):
    """Lets every call through, and rows join where at most `most` bytes come
    on top. Notes the tokens of each call it hears of before and after."""

    def __init__(self, most=GIB):
        self.calls, self.taught, self.most = [], [], most

    def width(self, wanted):
        return wanted

    def peek(self, wanted, beside=0):
        return wanted if beside <= self.most else None

    def fits(self, tokens):
        return True

    def begin(self, tokens):
        self.calls.append(tokens)

    def observe(self, tokens):
        self.taught.append(tokens)

    def relieve(self):
        return False


def wide_llama(head_dim=64):
    """32 KiB of cache a token in 8 layers, far more than a call works with, and more
    with larger heads."""
    from mlx_beam._vendor.mlx_lm.models import llama

    args = dict(hidden_size=64, num_hidden_layers=8, intermediate_size=64)
    heads = dict(num_attention_heads=8, num_key_value_heads=8, head_dim=head_dim)
    args = llama.ModelArgs(
        model_type="llama", rms_norm_eps=1e-5, vocab_size=64, **args, **heads
    )
    model = llama.Model(args)
    mx.eval(model.parameters())
    return model


def long_prompt(n, shift=0):
    return [1 + (i * 7 + shift) % 60 for i in range(n)]


def settled():
    """What MLX holds once nothing goes any more: the GPU lets go of the buffers of a
    command after its result is there, up to 35 MiB later (2026-12-25, M5 Ultra), and
    one cannot wait for the stream of an engine that is gone."""
    gc.collect()
    mx.synchronize()
    held, alike = mx.get_active_memory(), 0
    while alike < 5:
        time.sleep(0.01)
        before, held = held, mx.get_active_memory()
        alike = alike + 1 if held == before else 0
    return held


def reckoned(engine, room):
    """A valve on a machine with `room` bytes for the caches of `engine`, by their
    shapes: those of its rows, of the prompts that wait and of the prompt cache. A call
    takes 4 MiB and what they get longer by. What MLX really holds meanwhile, the old
    buffers of one layer or of all, depends on the GPU."""
    gen = engine._gen

    def held():
        lots = [gen._prompt_batch, gen._generation_batch, *gen._parked]
        caches = [c for lot in lots for c in lot.prompt_cache]
        caches += [c for seq in gen._unprocessed_sequences for c in seq[3] or ()]
        return sum(c.nbytes for c in caches) + engine.prefix_store.nbytes

    ticks = iter(range(10**6))
    return PrefillValve(
        active=held,
        peak=lambda: held() + 4 * MIB,
        begin_peak=lambda: None,
        pool=lambda: 0,
        give_back=lambda: None,
        free=lambda: room - held(),
        recommended=0,
        clock=lambda: 2.0 * next(ticks),  # every reading is past the cache's TTL
    )


def limited(room):
    """A valve on a machine with `room` bytes beside what MLX holds now, without
    what an engine of an earlier test left for the collector."""
    held = settled()
    mx.clear_cache()
    cap, ticks = held + room, iter(range(10**6))
    return PrefillValve(
        free=lambda: cap - mx.get_active_memory() - mx.get_cache_memory(),
        recommended=0,
        clock=lambda: 2.0 * next(ticks),  # every reading is past the cache's TTL
    )


def peak_of(work):
    """What `work` takes at most over what is held before it."""
    mx.synchronize()
    held = mx.get_active_memory()
    mx.reset_peak_memory()
    work()
    mx.synchronize()
    return mx.get_peak_memory() - held


def test_a_row_joins_others_only_where_their_caches_fit():
    """Without room for one more the newcomer waits, and the long row goes on
    alone."""
    valve = Told(most=0)
    gen = BatchGenerator(tiny_hybrid(), prefill_valve=valve, prefill_slice=4)
    (long_,) = gen.insert([list(range(1, 40))], max_tokens=[2])
    gen.next()
    (short,) = gen.insert([[7, 8, 9]], max_tokens=[2])
    done = []
    while len(done) < 2:
        done += [r.uid for r in gen.next()[1] if r.finish_reason]
    gen.close()
    assert valve.calls == [4] * 9 + [2, 2] == valve.taught
    assert set(done) == {long_, short}


def finished(gen, prompt, **kwargs):
    """The last response of a prompt that `gen` answers alone."""
    gen.insert([prompt], max_tokens=[2], **kwargs)
    while True:
        for r in gen.next()[1]:
            if r.finish_reason:
                return r


@pytest.mark.parametrize("cut", [0, 480], ids=["whole", "cut back"])
@pytest.mark.parametrize("here", [0, 544, 32], ids=["nobody", "longer", "shorter"])
def test_as_many_rows_come_in_as_their_caches_have_room(here, cut):
    """Each row gets a cache as long as the longest, of those that are there and
    those that come. With room for three of them, six follow-ups at once come
    in by threes, or by twos beside a row that is there: its old buffers go,
    layer by layer. A cache cut back to its start is as short as what is left."""
    valve = Told()
    gen = BatchGenerator(
        tiny_llama(), prefill_valve=valve, prefill_slice=16, prefill_batch_size=8
    )
    told = finished(gen, [1 + i % 40 for i in range(500)])
    token = sum(c.nbytes for c in told.prompt_cache) // told.prompt_cache[0].offset
    for c in told.prompt_cache:
        c.trim(cut)
    longest, old, layer = told.prompt_cache[0].offset, 0, 0
    valve.calls.clear()
    if here:
        gen.insert([[1 + i % 40 for i in range(here + 160)]], max_tokens=[2])
        for _ in range(here // 16):
            gen.next()
        caches = gen._prompt_batch.prompt_cache
        old, layer = sum(c.nbytes for c in caches), caches[0].nbytes
        longest = max(longest, len(gen._prompt_batch.tokens[0]))
    valve.calls.clear()
    longest = -(longest + 5) // 256 * -256  # with room for the next call
    valve.most = 3 * longest * token - old + layer
    gen.insert(
        [[5, 6, 7, 8, 9, 3]] * 6,
        max_tokens=[2] * 6,
        caches=[copy.deepcopy(told.prompt_cache) for _ in range(6)],
        all_tokens=[list(told.all_tokens[: len(told.all_tokens) - cut])] * 6,
    )
    done = 0
    for _ in range(100):
        done += sum(r.finish_reason is not None for r in gen.next()[1])
    gen.close()
    assert done == 6 + bool(here)
    assert valve.calls[0] == 15  # at once, and 3 rows of 5 tokens


def test_a_follow_up_without_room_for_its_cache_gets_that_of_older_entries():
    """The conversation is copied for it. The others go, oldest first and no more
    than it needs."""
    from mlx_beam.engine import Engine, GenerationRequest

    mem = Memory(active=22 * GIB, free=100 * MIB, recommended=0)
    with Engine(tiny_hybrid(), prefill_slice=64) as engine:
        said = []
        for n in range(4):
            prompt = [n + 1, 7, 11]
            events = engine.submit(GenerationRequest(prompt, max_tokens=2))
            said.append(prompt + [e.token for e in events])
        valve, store = mem.valve(), engine.prefix_store
        valve.make_room = lambda sizes: PrefillValve.make_room(
            valve, [250 * MIB] + [0] * (len(sizes) - 1)
        )
        evict = store.evict_one

        def evict_one():
            mem.free += 100 * MIB
            return evict()

        store.evict_one = evict_one
        engine.prefill_valve = engine._gen.prefill_valve = valve
        stream = engine.submit(GenerationRequest(said[1] + [5, 9], max_tokens=2))
        assert len(list(stream)) == 2 and stream.prompt_cached > 0
        kept = [store.has(engine.model_key, tokens) for tokens in said]
        h = engine.health()
    assert h["prefill_valve"]["refused"] == 0
    assert h["prompt_cache"]["evicted_for_memory"] == 2
    # The follow-up is in the place of the conversation it continues.
    assert kept == [False, False, False, True]


def test_a_follow_up_takes_the_place_of_its_own_conversation():
    """MLX's own memory: there is room for half of the cache. Once the entry of
    the conversation has gone, each layer's old buffers go as it is copied."""
    from mlx_beam.engine import Engine, GenerationRequest

    first = long_prompt(2000)
    with Engine(wide_llama(), prefill_slice=256) as engine:
        events = engine.submit(GenerationRequest(first, max_tokens=2))
        first += [e.token for e in events]
        room = engine.prefix_store.nbytes // 2
        assert room > 30 * MIB
        valve = limited(room)
        engine.prefill_valve = engine._gen.prefill_valve = valve
        put, took = engine._gen._put_together, []
        engine._gen._put_together = lambda: took.append(peak_of(put)) or not (
            engine._gen._apart
        )
        stream = engine.submit(GenerationRequest([*first, 5, 9], max_tokens=2))
        assert len(list(stream)) == 2 and stream.prompt_cached > 1900
        h = engine.health()
    assert h["prefill_valve"]["refused"] == 0
    assert h["prompt_cache"]["evicted_for_memory"] == 1
    assert max(took) <= room


def test_a_follow_up_whose_cached_prefix_finds_no_room_is_read_from_its_start(caplog):
    """Its conversation is the only entry. Once that has gone the prompt runs
    without it: the answer is the one it would have had."""
    from mlx_beam.engine import Engine, GenerationRequest

    first, answers = [1, 7, 11], []
    for has_room in (True, False):
        with Engine(tiny_hybrid(), prefill_slice=64) as engine:
            events = engine.submit(GenerationRequest(first, max_tokens=2))
            prompt = [*first, *(e.token for e in events), 5, 9]
            valve = Told()
            valve.make_room = lambda sizes, ok=has_room: ok * len(sizes)
            engine.prefill_valve = engine._gen.prefill_valve = valve
            stream = engine.submit(GenerationRequest(prompt, max_tokens=4))
            answers.append([e.token for e in stream])
            h = engine.health()
        assert stream.prompt_cached == (5 if has_room else 0)
        assert h["prefill_valve"]["refused"] == 0
    assert answers[0] == answers[1] and len(answers[0]) == 4
    assert "with 5 tokens prefilled, 5 of them from the prompt cache" in caplog.text
    assert "found no room for the copy of its cache" in caplog.text


@pytest.mark.parametrize("bits", [8, None])
def test_a_follow_up_that_runs_out_of_room_is_read_from_its_start_where_that_helps(
    bits, caplog
):
    """After calls of its own. While it is read a quantized entry takes its codes
    beside it at full precision, and from the start it does without them. Any
    other prompt takes the same again: it is refused."""
    from mlx_beam.engine import ContextTooLong, Engine, GenerationRequest, KVPolicy

    class Tight(Told):
        """No room behind the first call of a follow-up."""

        def width(self, wanted):
            seqs, batch = gen._currently_processing, gen._prompt_batch
            is_restored = bool(seqs) and len(batch.tokens[0]) > seqs[0][1]
            return None if is_restored and seqs[0][1] else wanted

    policy = {} if bits is None else {"kv_policy": KVPolicy(bits=bits)}
    with Engine(tiny_llama(), prefill_slice=64, **policy) as engine:
        first = long_prompt(300)
        events = engine.submit(GenerationRequest(first, max_tokens=2))
        prompt = [*first, *(e.token for e in events), *long_prompt(200, 5)]
        gen, valve = engine._gen, Tight()
        engine.prefill_valve = gen.prefill_valve = valve
        stream = engine.submit(GenerationRequest(prompt, max_tokens=2))
        if bits is None:
            with pytest.raises(ContextTooLong, match="366 of it prefilled"):
                list(stream)
        else:
            answer = [e.token for e in stream]
            assert len(answer) == 2 and stream.prompt_cached == 0
            with Engine(engine.model, prefill_slice=64, **policy) as fresh:
                told = fresh.submit(GenerationRequest(prompt, max_tokens=2))
                assert answer == [e.token for e in told]
        refused = engine.health()["prefill_valve"]["refused"]
    assert refused == (bits is None)
    assert ("read again a prompt with 366 tokens" in caplog.text) == (bits is not None)


@pytest.mark.parametrize("at", [1, 1000], ids=["together", "later"])
def test_prompts_that_do_not_fit_together_run_one_after_the_other(at, caplog):
    """With room for the longest one: of the others the one that has read less starts
    again when that is done, and nobody comes in before."""
    from mlx_beam.engine import Engine, GenerationRequest

    prompts = [long_prompt(3000), long_prompt(2000, 3), long_prompt(900, 5)]
    model = wide_llama()

    def answers(room):
        """The others are submitted once `at` tokens of the first are read."""
        others = []
        with Engine(model, prefill_slice=128, prompt_concurrency=3) as engine:
            gen, submit = engine._gen, engine.submit
            if room is not None:
                engine.prefill_valve = gen.prefill_valve = reckoned(engine, room)
            next_ = gen.next

            def next_and_submit():
                out, tokens = next_(), gen._prompt_batch.tokens
                if not others and tokens and len(tokens[0]) >= at:
                    others.extend(submit(request(p)) for p in prompts[1:])
                return out

            gen.next = next_and_submit
            out = [[e.token for e in submit(request(prompts[0]))]]
            out += [[e.token for e in stream] for stream in others]
            return out, engine.health()["prefill_valve"]["refused"]

    def request(prompt):
        return GenerationRequest(prompt, max_tokens=2)

    # 32 KiB a token: the cache of 3000 takes 94 MiB, the first two prompts at their
    # ends 156.
    told, _ = answers(None)
    assert answers(125 * MIB) == (told, 0) and all(len(out) == 2 for out in told)
    assert 1 <= caplog.text.count("read again") <= 2, caplog.text


class ShortOfRoom(Told):
    """No room beside `rows` answers as long as one of them has a checkpoint. Notes
    the checkpoints there are at each call without room."""

    def __init__(self, engine, rows):
        super().__init__()
        self.engine, self.rows, self.beside, self.kept = engine, rows, [], []

    def width(self, wanted):
        rows = len(self.engine._gen._generation_batch)
        kept = {p for row in self.engine._bookkeeping.values() for p in row[1]}
        if rows == self.rows and kept:
            self.kept.append(kept)
            self.stalled_calls += 1
            return None
        self.beside.append(rows)
        return wanted


def answers_and_a_prompt(requests, late):
    """The answers to `requests`, and the valve: `late` comes when all of them are
    being written, and has no room as long as they hold a checkpoint."""
    from mlx_beam.engine import Engine

    # One step of the answers between two calls of the prompt, however long those take.
    with Engine(tiny_hybrid(), decode_share=0) as engine:
        gen, next_, came = engine._gen, engine._gen.next, []
        engine.prefill_valve = gen.prefill_valve = ShortOfRoom(engine, len(requests))
        all_are_there = threading.Event()

        def next_and_submit():
            """In the worker, so that the prompt comes at a known step."""
            all_are_there.wait(30)
            if not came and len(gen._generation_batch) == len(requests):
                came.append(engine.submit(late))
            return next_()

        gen.next = next_and_submit
        streams = [engine.submit(request) for request in requests]
        all_are_there.set()
        answers = [[event.token for event in stream] for stream in streams]
        assert len(list(came[0])) == late.max_tokens
        return answers, engine.prefill_valve, engine.health()["prompt_cache"]


def test_a_row_gives_up_its_checkpoint_before_a_prompt_has_to_wait(monkeypatch):
    """The recurrent state at the end of a prompt is kept for the next turn. Without
    room, and with nothing in the prompt cache, it goes: the next prompt is read
    beside the answer, not behind it, and the answer stays the same."""
    from mlx_beam.engine import Engine, GenerationRequest, core

    # The answer has to be there still when the prompt is tried again.
    monkeypatch.setattr(core, "STALL_SLEEP_S", 0)
    first = GenerationRequest(list(range(1, 20)), max_tokens=40)
    with Engine(tiny_hybrid()) as engine:
        alone = [event.token for event in engine.submit(first)]
    late = GenerationRequest(list(range(20, 50)), max_tokens=2)
    answers, valve, health = answers_and_a_prompt([first], late)
    assert valve.beside == [0, 1] and valve.stalled_calls == 1
    assert health["checkpoints_given_up"] == 1 and answers == [alone]


def test_the_checkpoint_that_the_next_turn_starts_from_goes_last(monkeypatch):
    """One goes at a time, the oldest first. The next turn of the first row goes back
    to token 10, not to the end of its prompt; for the second row nothing is known.
    The end of its system block, token 3, serves other conversations too."""
    from mlx_beam.engine import GenerationRequest, core

    monkeypatch.setattr(core, "STALL_SLEEP_S", 0)
    first, second = list(range(1, 20)), list(range(20, 50))
    rows = [
        GenerationRequest(first, max_tokens=60, boundaries=(4, 10), resume_at=10),
        GenerationRequest(second, max_tokens=60, boundaries=(3, 6, 25), system_end=3),
    ]
    late = GenerationRequest(list(range(1, 9)), max_tokens=2)
    _, valve, health = answers_and_a_prompt(rows, late)
    kept = [*valve.kept, set()]
    gone = [before - after for before, after in zip(kept, kept[1:], strict=False)]
    assert gone == [{4}, {6}, {18}, {25}, {3}, {10}, {29}]
    assert health["checkpoints_given_up"] == 7


def test_a_prompt_that_starts_again_is_the_next_and_the_others_read_alone():
    """Two rows find room for their first call only. The one that read least goes,
    and nobody comes in its place; then it comes before those that wait."""
    from mlx_beam.engine import Engine, GenerationRequest

    gate, order = threading.Event(), []

    class ForOne(Told):
        def width(self, wanted):
            assert gate.wait(10), "the gate was never opened"
            rows = gen._currently_processing
            if (lengths := [row[2] for row in rows]) not in order[-1:]:
                order.append(lengths)
            assert len(order) < 20, "the prompts take each other's place for ever"
            return None if len(rows) > 1 and rows[-1][1] else wanted

    with Engine(tiny_llama(), prefill_slice=8, prompt_concurrency=2) as engine:
        gen = engine._gen
        engine.prefill_valve = gen.prefill_valve = ForOne()
        requests = [
            GenerationRequest(long_prompt(n), max_tokens=2) for n in (90, 60, 30)
        ]
        streams = [engine.submit(r) for r in requests]
        gate.set()
        assert [len(list(s)) for s in streams] == [2, 2, 2]
    # The first may have come in before the others were there.
    assert order[order[0] == [90] :] == [[90, 60], [90], [60, 30], [60], [30]]


def test_a_follow_up_whose_call_has_no_room_is_not_read_again():
    """The copy of its cache had room and is made. Read from its start the prompt
    comes to the same end, after minutes where it is long."""
    from mlx_beam.engine import ContextTooLong, Engine, GenerationRequest

    begun = []

    class Full(Told):
        """No room for a call once a row holds 250 tokens."""

        def takes(self, tokens):
            return GIB

        def make_room(self, sizes):
            return sizes.index(GIB) if GIB in sizes else len(sizes)

        def width(self, wanted):
            tokens = gen._prompt_batch.tokens
            return None if tokens and len(tokens[0]) >= 250 else wanted

        def begin(self, tokens):
            begun.append(tokens)

    with Engine(tiny_llama(), prefill_slice=64) as engine:
        first = long_prompt(300)
        said = engine.submit(GenerationRequest(first, max_tokens=2))
        first += [e.token for e in said]
        gen = engine._gen
        engine.prefill_valve = gen.prefill_valve = Full()
        stream = engine.submit(
            GenerationRequest(first + long_prompt(100, 5), max_tokens=2)
        )
        with pytest.raises(ContextTooLong):
            list(stream)
        assert begun == [] and engine.health()["prefill_valve"]["refused"] == 1


def test_the_row_with_the_least_to_read_again_starts_again():
    """A follow-up has read as much as the prompt beside it, but would have to read its
    conversation too, whose entry is gone. Both are there before the first round, else
    the second waits and nobody has to go."""
    from mlx_beam.engine import Engine, GenerationRequest

    with Engine(wide_llama(), prefill_slice=128, prompt_concurrency=2) as engine:
        first = long_prompt(2000)
        told = engine.submit(GenerationRequest(first, max_tokens=2))
        first += [e.token for e in told]
        read, gate = [], threading.Event()
        # 32 KiB a token: 47 and 109 MiB once they are read, 219 together. There is room
        # for both and the entry at first.
        valve = reckoned(engine, 210 * MIB)
        begin, admit = valve.begin, engine._admit
        valve.begin = lambda tokens: read.append(tokens) or begin(tokens)
        engine._admit = lambda *args, **of: gate.wait(10) and admit(*args, **of)
        engine.prefill_valve = engine._gen.prefill_valve = valve
        prompts = [long_prompt(1500, 3), first + long_prompt(1500, 5)]
        streams = [engine.submit(GenerationRequest(p, max_tokens=2)) for p in prompts]
        gate.set()
        assert [len(list(stream)) for stream in streams] == [2, 2]
    assert [stream.restarts for stream in streams] == [1, 0]
    assert sum(read) < 2 * 1500 + 1500


def test_a_cache_is_copied_where_no_call_fits_that_would_take_the_copy_along():
    """Else the refusal would blame the copy, and the prompt be read again without its
    cache, to be refused at the same place."""

    class NoCall(Told):
        def peek(self, wanted, beside=0):
            return None

        def width(self, wanted):
            return None

    gen = BatchGenerator(wide_llama(), prefill_valve=Told(), prefill_batch_size=1)
    told = finished(gen, long_prompt(600))
    gen.close()
    gen = BatchGenerator(wide_llama(), prefill_valve=NoCall(), prefill_batch_size=1)
    gen.insert(
        [long_prompt(50, 3)],
        max_tokens=[2],
        caches=[told.prompt_cache],
        all_tokens=[list(told.all_tokens)],
    )
    gen.next()
    copied = not gen._apart and len(gen._prompt_batch) == 1
    gen.close()
    assert copied


def test_a_follow_up_cancelled_before_its_cache_is_copied_takes_nothing():
    """Two of one conversation, whose memory the second still holds: what the
    first gives back is not computed only to be thrown away."""

    class Full(Told):
        is_full = False

        def make_room(self, sizes):
            return 0 if self.is_full else len(sizes)

    valve = Full()
    gen = BatchGenerator(wide_llama(), prefill_valve=valve, prefill_batch_size=1)
    told = finished(gen, long_prompt(3000))
    valve.is_full = True
    uid, _ = gen.insert(
        [long_prompt(50, 3), long_prompt(50, 5)],
        max_tokens=[2, 2],
        caches=[copy.deepcopy(told.prompt_cache) for _ in range(2)],
        all_tokens=[list(told.all_tokens)] * 2,
    )
    del told
    gen.next()
    assert gen._apart and gen._prompt_batch.uids == [uid]
    left = []
    taken = peak_of(lambda: left.append(gen.remove([uid], return_prompt_caches=True)))
    gen.close()
    assert left == [{}] and taken < 8 * MIB


def test_a_follow_up_cancelled_after_another_came_in_takes_nothing_either():
    """The round after it came in was held back, and in the next a second prompt
    came in, before any call copied the caches."""

    class Shut(Told):
        def width(self, wanted):
            return None if gen.stall_streak or len(gen._prompt_batch) > 1 else wanted

    gen = None
    gen = BatchGenerator(
        wide_llama(), prefill_valve=Shut(), prefill_slice=64, prefill_batch_size=4
    )
    told = finished(gen, long_prompt(2000, 3))
    gen.insert([long_prompt(600)], max_tokens=[2])
    for _ in range(3):
        gen.next()
    (uid,) = gen.insert(
        [long_prompt(50, 5)],
        max_tokens=[2],
        caches=[copy.deepcopy(told.prompt_cache)],
        all_tokens=[list(told.all_tokens)],
    )
    del told
    gen.next()
    gen.insert([long_prompt(100, 9)], max_tokens=[2])
    gen.next()
    assert gen._apart and len(gen._prompt_batch) == 3
    left = gen.remove([uid], return_prompt_caches=True)
    gen.close()
    assert left == {}


def test_a_row_cancelled_while_it_decodes_gives_its_cache_back():
    """Its prompt was in the prompt cache, so it came in beside a long one and went
    on to decode at once. The caches of those that are read wait for their copy."""
    # A step a turn: with a slow prefill the row would end before it is cancelled.
    gen = BatchGenerator(
        tiny_llama(),
        prefill_valve=Told(),
        prefill_slice=16,
        prefill_batch_size=2,
        decode_share=0,
    )
    told = finished(gen, long_prompt(100, 3))
    gen.insert([long_prompt(500)], max_tokens=[2])
    for _ in range(4):
        gen.next()
    tokens = list(told.all_tokens)
    (uid,) = gen.insert(
        [tokens[-1:]],
        max_tokens=[50],
        caches=[copy.deepcopy(told.prompt_cache)],
        all_tokens=[tokens[:-1]],
    )
    written = sum(r.uid == uid for _ in range(2) for r in gen.next()[1])
    assert written and gen._apart and uid in gen._generation_batch.uids
    left = gen.remove([uid], return_prompt_caches=True)
    gen.close()
    assert uid in left and len(left[uid][1]) >= len(tokens) - 1 + written


def test_rows_that_park_before_their_caches_are_copied_leave_no_layer_behind():
    """What waits for its copy is a layer the next call writes into."""
    gen = BatchGenerator(tiny_llama(), prefill_slice=16, prefill_batch_size=2)
    told = finished(gen, [1 + i % 40 for i in range(300)])
    gen.insert(
        [[5, 6, 7, 8, 9, 3] * 20, [7, 8, 9, 3, 4, 5] * 20],
        max_tokens=[2, 2],
        caches=[copy.deepcopy(told.prompt_cache) for _ in range(2)],
        all_tokens=[list(told.all_tokens)] * 2,
    )
    gen._prompt_batch.extend(gen._make_batch(2))
    batch = gen._prompt_batch
    gen._apart = gen._not_copied()
    for row in (1, 0):
        gen._park([row])
    gen._take(1)
    left = [c for c, _ in gen._apart if not any(c is b for b in batch.prompt_cache)]
    gen.close()
    assert len(batch) == 1 and left == []


def test_a_row_that_parks_holds_buffers_of_its_own_at_once():
    """MLX's own memory: until then it would hold the buffers of all rows beside
    the new ones of those that stay."""
    gen = BatchGenerator(wide_llama(), prefill_slice=256, prefill_batch_size=3)
    gen.insert([long_prompt(1500, n) for n in range(3)], max_tokens=[2] * 3)
    while min(map(len, gen._prompt_batch.tokens), default=0) < 1024:
        gen.next()
    mx.synchronize()
    held = mx.get_active_memory()
    gen._park([1, 2])
    mx.synchronize()
    grown = mx.get_active_memory() - held
    gen.close()
    assert grown < MIB


def test_prompts_that_wait_hold_no_memory_that_the_one_before_them_needs():
    """Two follow-ups wait behind a prompt that needs the memory of their conversation.
    It goes from the prompt cache; they are read from their start, in their order."""
    from mlx_beam.engine import Engine, GenerationRequest

    model, first, answers = wide_llama(), long_prompt(2000), []

    def behind(gate, width, wanted):
        assert gate.wait(10), "the gate was never opened"
        return width(wanted)

    # 32 KiB a token: the conversation has 63 MiB, the prompt takes 94.
    for room, cached in ((130 * MIB, 0), (GIB, 2002)):
        gate = threading.Event()
        with Engine(model, prefill_slice=128, prompt_concurrency=1) as engine:
            told = engine.submit(GenerationRequest(first, max_tokens=2))
            follow_up = [*first, *(e.token for e in told)]
            valve = reckoned(engine, room)
            valve.width = functools.partial(behind, gate, valve.width)
            engine.prefill_valve = engine._gen.prefill_valve = valve
            streams = [
                engine.submit(GenerationRequest(p, max_tokens=2))
                for p in (long_prompt(3000, 3), follow_up + [5], follow_up + [7, 9])
            ]
            gate.set()
            answers.append([[e.token for e in stream] for stream in streams])
            assert engine.health()["prefill_valve"]["refused"] == 0
        assert [stream.prompt_cached for stream in streams] == [0, cached, cached]
    assert answers[0] == answers[1] and all(len(out) == 2 for out in answers[0])


def test_an_entry_that_goes_gives_its_memory_back():
    """MLX's own memory: nothing else holds the cache of the conversation that
    ended last."""
    from mlx_beam.engine import ContextTooLong, Engine, GenerationRequest

    freed = []
    with Engine(tiny_llama(), prefill_slice=64) as engine:
        for n in range(2):
            prompt = [1 + (n + i) % 40 for i in range(400)]
            list(engine.submit(GenerationRequest(prompt, max_tokens=2)))
        store, evict = engine.prefix_store, engine.prefix_store.evict_one

        def evict_one():
            held, entries = mx.get_active_memory(), store.nbytes
            is_gone = evict()
            freed.append((entries - store.nbytes, held - mx.get_active_memory()))
            return is_gone

        store.evict_one = evict_one
        engine.prefill_valve = engine._gen.prefill_valve = Stalled()
        with pytest.raises(ContextTooLong):
            list(engine.submit(GenerationRequest([50, 3, 9], max_tokens=2)))
    entries = [(size, gone) for size, gone in freed if size]
    assert len(entries) == 2 and all(gone >= size for size, gone in entries)


def test_an_answer_the_prompt_cache_does_not_keep_holds_no_memory():
    """MLX's own memory, with nothing to do and no next prompt."""
    from mlx_beam.engine import Engine, GenerationRequest

    with Engine(wide_llama(), prefill_slice=256, prompt_cache_bytes=MIB) as engine:
        gc.collect()
        before = mx.get_active_memory()
        request = GenerationRequest(long_prompt(2000), max_tokens=2)
        assert len(list(engine.submit(request))) == 2
        assert engine.health()["prompt_cache"]["refused_for_size"] == 1
        # The last token goes out just before the worker lets go of the cache.
        ends = time.monotonic() + 5
        while (held := mx.get_active_memory() - before) > MIB:
            assert time.monotonic() < ends, f"{held / MIB:.0f} MiB still held"
            time.sleep(0.01)


def test_the_next_prompt_finds_the_memory_of_an_answer_that_was_not_kept():
    """No entry goes for what nobody needs any more."""
    from mlx_beam.engine import Engine, GenerationRequest

    ended = []

    class Held(Told):
        """No room while the cache of the last answer is there."""

        def width(self, wanted):
            return None if any(cache() is not None for cache in ended) else wanted

    with Engine(tiny_llama(), prefill_slice=64) as engine:
        list(engine.submit(GenerationRequest([3, 7, 11], max_tokens=2)))
        store = engine.prefix_store

        def refuse(model, tokens, cache, **kwargs):
            ended.extend(map(weakref.ref, cache))

        insert, store.insert = store.insert, refuse
        list(engine.submit(GenerationRequest(long_prompt(300), max_tokens=2)))
        store.insert = insert
        engine.prefill_valve = engine._gen.prefill_valve = Held()
        list(engine.submit(GenerationRequest([50, 3, 9], max_tokens=2)))
        assert ended and engine.health()["prompt_cache"]["evicted_for_memory"] == 0


def test_caches_go_into_one_buffer_layer_by_layer():
    """A round that has room for some layers only leaves the others for the next
    ones, and nobody else comes in meanwhile. The answers are the same."""
    prompts = [long_prompt(300), long_prompt(40, 3), long_prompt(50, 5)]

    def answers(valve):
        gen = BatchGenerator(
            wide_llama_, prefill_valve=valve, prefill_slice=64, prefill_batch_size=2
        )
        uids = gen.insert(prompts[:1], max_tokens=[4])
        gen.next()
        uids += gen.insert(prompts[1:], max_tokens=[4, 4])
        tokens, seen = {uid: [] for uid in uids}, []
        for _ in range(200):
            for r in gen.next()[1]:
                tokens[r.uid].append(r.token)
            seen.append((len(gen._apart), len(gen._prompt_batch)))
        gen.close()
        return list(tokens.values()), seen

    class Tight(Told):
        """No room for all at once, then for three layers, then for none."""

        asked = 0

        def make_room(self, sizes):
            self.asked += 1
            return 3 * (self.asked % 3 == 2)

    wide_llama_ = wide_llama()
    told, _ = answers(Told())
    out, seen = answers(Tight())
    assert out == told and all(len(tokens) == 4 for tokens in out)
    assert [5, 2] in map(list, seen) and [2, 2] in map(list, seen)


@pytest.mark.parametrize("block", [None, 100])
@pytest.mark.parametrize("has_room", [False, True])
def test_caches_are_copied_in_the_call_only_where_both_have_room(
    has_room, block, monkeypatch
):
    """A call that copies on its way is not told to the valve. One over an image
    block is as wide as the block."""

    class Room(Told):
        """At the first question for the caches and the call after them."""

        def __init__(self):
            super().__init__()
            self.asked, self.told = [], []

        def make_room(self, sizes):
            self.asked.append(sizes)
            return len(sizes) - (len(self.asked) == 1 and not has_room)

        def observe(self, tokens):
            self.told.append(tokens)

    valve = Room()
    gen = BatchGenerator(
        wide_llama(), prefill_valve=valve, prefill_slice=64, prefill_batch_size=2
    )
    gen.insert([long_prompt(300)], max_tokens=[4])
    gen.next()
    valve.told.clear()
    if block:
        gen._prompt_batch.block_widths = lambda width, coming=(): (width, block, {})
    generate = sys.modules[BatchGenerator.__module__]
    room, own = [], generate._own_buffers
    monkeypatch.setattr(
        generate, "_own_buffers", lambda c, n: own(c, n) or room.append(n)
    )
    gen.insert([long_prompt(200, 3)], max_tokens=[4])
    while len(gen._prompt_batch) < 2:
        gen.next()
    caches = [c.nbytes for c in gen._prompt_batch.prompt_cache if c.nbytes]
    gen.close()
    assert set(room) == {block or 64}
    first = valve.asked[0]
    call = 2 * (block or 64)
    assert len(first) == len(caches) + 1 and first[-1] == valve.takes(call)
    assert valve.told == ([] if has_room else [call])
    assert len(valve.asked) == (1 if has_room else 2)


def test_a_newcomer_that_goes_before_its_caches_are_copied_leaves_nothing_behind():
    """Its row came in, not one layer had room, and it is taken out again. The row
    that stays needs no room for a copy then, and holds its own memory only."""

    class Full(Told):
        is_full = False

        def make_room(self, sizes):
            return 0 if self.is_full else len(sizes)

    valve = Full()
    gen = BatchGenerator(
        wide_llama(), prefill_valve=valve, prefill_slice=64, prefill_batch_size=2
    )
    gen.insert([long_prompt(1500)], max_tokens=[4])
    for _ in range(6):
        gen.next()
    mx.synchronize()
    alone = mx.get_active_memory()
    (uid,) = gen.insert([long_prompt(200, 3)], max_tokens=[4])
    valve.is_full = True
    gen.next()
    assert gen._apart and len(gen._prompt_batch) == 2 and gen.stalled_calls == 1
    gen.remove([uid])
    mx.synchronize()
    # Room for one more call of 256 tokens at the most.
    assert mx.get_active_memory() - alone <= 256 * 32 * 1024
    for _ in range(40):
        gen.next()
    stalled, is_done = gen.stalled_calls, not gen._currently_processing
    gen.close()
    assert stalled == 1 and is_done


@pytest.mark.parametrize("older", [1, 2])
def test_a_prompt_cancelled_beside_some_that_wait_frees_its_memory_at_once(older):
    """MLX's own memory, and not one layer has room for all rows. What the cancelled
    prompt read is not copied to be kept, and those that wait, which would hold it,
    come in again, in their order. A second older row that has read little stays: its
    caches are computed with those of all, so one layer goes after the other."""
    from mlx_beam.engine import Engine, GenerationRequest

    class Short(Told):
        """Room for 20 MiB, from the time the last prompts come, and for 100 when
        rows leave: more than a layer of all rows, less than it takes twice."""

        is_short, room = False, 20 * MIB

        def make_room(self, sizes):
            if not self.is_short:
                return len(sizes)
            return sum(end <= self.room for end in itertools.accumulate(sizes))

    valve, streams, held, peaks, queued = Short(), [], [], [], []
    with Engine(
        wide_llama(), prefill_slice=64, prompt_concurrency=5, decode_concurrency=5
    ) as engine:
        gen = engine._gen
        engine.prefill_valve = gen.prefill_valve = valve
        next_, remove = gen.next, gen.remove

        def submit(*lengths):
            for n in lengths:
                request = GenerationRequest(long_prompt(n, n), max_tokens=2)
                streams.append(engine.submit(request))

        def step():
            """In the worker, before each round."""
            read = [len(tokens) for tokens in gen._prompt_batch.tokens or [[]]]
            if len(streams) < older and read[0] >= 1536:
                submit(2500)
            elif len(streams) == older and read[0] >= 1536 and read[-1] >= 64:
                valve.is_short = True
                submit(200, 210)
            elif len(gen.rows_waiting) == 2 and not held:
                mx.synchronize()
                held.append(mx.get_active_memory())
                streams[0].cancel()
            elif len(held) == 1:
                mx.synchronize()
                held.append(mx.get_active_memory())
                queued.extend(len(seq[1][0]) for seq in gen._unprocessed_sequences)
                valve.is_short = False
            return next_()

        def measured(*args, **kwargs):
            out, valve.room = [], 100 * MIB
            peaks.append(peak_of(lambda: out.append(remove(*args, **kwargs))))
            return out[0]

        gen.next, gen.remove = step, measured
        submit(3000)
        assert list(streams[0]) == []
        assert [len(list(stream)) for stream in streams[1:]] == [2] * (older + 1)
    # 1536 tokens of 32 KiB, with room for another call of 256.
    assert held[0] - held[1] >= 40 * MIB
    # A layer takes 93 MiB with its padded rows, all eight at once 512.
    assert max(peaks) < 128 * MIB
    assert queued == [199, 209]


def test_the_free_memory_is_read_again_once_however_many_layers_are_copied():
    """`vm_stat` takes some ms. A row that comes back into the empty batch has its
    own buffers already."""
    reads = []
    valve = PrefillValve(
        free=lambda: reads.append(1) or 1, recommended=0, clock=lambda: 10.0
    )
    gen = BatchGenerator(wide_llama(), prefill_slice=256, prefill_batch_size=3)
    gen.insert([long_prompt(600, n) for n in range(3)], max_tokens=[2] * 3)
    for _ in range(2):
        gen.next()
    valve._total_cached = (10.0, 1)
    gen.prefill_valve = valve
    counts = []
    for work in (
        lambda: gen._park([1, 2]),
        lambda: gen._park([0]),
        lambda: gen._take(0),
        lambda: gen.remove([gen._parked[0].uids[0]], return_prompt_caches=True),
    ):
        reads.clear()
        work()
        counts.append(len(reads))
    gen.close()
    assert counts == [1, 1, 0, 1]


def test_newcomers_that_wait_for_room_wait_on_when_one_of_them_goes():
    """The copy for those that are left takes room as well, as much as with the one
    that went: none is made while there is none."""

    class Full(Told):
        is_full, asked = False, []

        def make_room(self, sizes):
            self.asked.append(sizes)
            return 0 if self.is_full else len(sizes)

    valve = Full()
    gen = BatchGenerator(
        wide_llama(), prefill_valve=valve, prefill_slice=64, prefill_batch_size=3
    )
    gen.insert([long_prompt(1500)], max_tokens=[4])
    for _ in range(6):
        gen.next()
    mx.synchronize()
    alone = mx.get_active_memory()
    _, uid = gen.insert([long_prompt(200, 3), long_prompt(180, 5)], max_tokens=[4] * 2)
    valve.is_full = True
    gen.next()
    with_all = valve.asked[-1]
    gen.remove([uid])
    gen.next()
    mx.synchronize()
    assert mx.get_active_memory() - alone <= 256 * 32 * 1024
    assert valve.asked[-1] == with_all and len(with_all) == 8
    assert len(gen._prompt_batch) == 2 and gen.stalled_calls == 2
    valve.is_full, done = False, 0
    for _ in range(60):
        done += sum(r.finish_reason is not None for r in gen.next()[1])
    gen.close()
    assert done == 2


def test_layers_that_were_copied_are_asked_for_again_when_a_row_leaves():
    """Three of eight had room before the round stalled. One of the two that came in
    goes: these three are cut in the next copy too, not in the call behind it."""

    class Partly(Told):
        answers, asked = [], []

        def make_room(self, sizes):
            self.asked.append(sizes)
            return self.answers.pop(0) if self.answers else len(sizes)

    valve = Partly()
    gen = BatchGenerator(
        wide_llama(), prefill_valve=valve, prefill_slice=64, prefill_batch_size=3
    )
    gen.insert([long_prompt(1500)], max_tokens=[4])
    for _ in range(6):
        gen.next()
    _, uid = gen.insert([long_prompt(200, 3), long_prompt(180, 5)], max_tokens=[4] * 2)
    # To all layers in the call, to all now, and to those that are left.
    valve.answers += [3, 3, 0]
    gen.next()
    assert len(gen._apart) == 5 and len(gen.rows_waiting) == 2
    gen.remove([uid])
    valve.asked.clear()
    gen.next()
    gen.close()
    *layers, _ = valve.asked[0]
    # Three rows in the five that wait, two are left in those that were copied.
    assert len(layers) == 8 and [2 * size for size in layers[3:]] == [
        3 * size for size in layers[:3] + layers[:2]
    ]


@pytest.mark.parametrize("prompt, room", [(1, 1), (21, 20), (300, 64)])
def test_new_buffers_have_room_for_the_next_call_only(prompt, room, monkeypatch):
    """A prompt whose rest is short does not wait for the room of a whole slice."""
    generate = sys.modules[BatchGenerator.__module__]
    given, own = set(), generate._own_buffers
    monkeypatch.setattr(
        generate, "_own_buffers", lambda c, n: own(c, n) or given.add(n)
    )
    gen = BatchGenerator(tiny_llama(), prefill_valve=Told(), prefill_slice=64)
    gen.insert([long_prompt(prompt)], max_tokens=[2])
    gen.next()
    gen.close()
    assert given == {room}


def test_a_prompt_that_starts_again_keeps_its_place_in_the_queue_count():
    """Between its leaving and its coming back no other request takes it."""
    from mlx_beam.engine import Engine, GenerationRequest
    from tests.test_speculative import submit_together

    class ForOne(Told):
        def width(self, wanted):
            assert len(seen) < 20, "the prompts take each other's place for ever"
            rows = gen._currently_processing
            return None if len(rows) > 1 else wanted

    seen = []
    with Engine(tiny_llama(), prefill_slice=8, prompt_concurrency=2) as engine:
        gen, insert = engine._gen, engine._gen.insert_segments
        engine.prefill_valve = gen.prefill_valve = ForOne()

        def counting(*args, **kwargs):
            seen.append(engine._open)
            return insert(*args, **kwargs)

        gen.insert_segments = counting
        prompts = [GenerationRequest(long_prompt(n), max_tokens=2) for n in (90, 60)]
        streams = submit_together(engine, prompts)
        assert [len(list(s)) for s in streams] == [2, 2]
    # Both come in, and one of them a second time beside the other.
    assert len(seen) == 3 and seen[2] == 2


def test_a_row_that_leaves_to_decode_takes_nothing_from_the_prompt_cache():
    """The caches of those that stay shrink, so no round waits for room."""

    class Full(Told):
        """No room for one layer once the rows are together."""

        is_full = False

        def make_room(self, sizes):
            return 0 if self.is_full else len(sizes)

    valve = Full()
    gen = BatchGenerator(
        wide_llama(), prefill_valve=valve, prefill_slice=64, prefill_batch_size=2
    )
    gen.insert([long_prompt(600), long_prompt(80, 3)], max_tokens=[4, 4])
    while len(gen._prompt_batch) < 2:
        gen.next()
    valve.is_full = True
    for _ in range(40):
        gen.next()
    stalled, is_done = gen.stalled_calls, not gen._currently_processing
    gen.close()
    assert not stalled and is_done


def test_rows_that_join_or_part_do_not_raise_the_price():
    """MLX's own memory: the call that copies the caches of all rows on its way
    teaches nothing, the others beside the long row do."""
    valve = PrefillValve(free=lambda: 64 * GIB, recommended=0)
    gen = BatchGenerator(wide_llama(), prefill_valve=valve, prefill_slice=128)
    gen.insert([long_prompt(3000)], max_tokens=[2])
    while len((gen._prompt_batch.tokens or [[]])[0]) < 1500:
        gen.next()
    alone, before = valve.bytes_per_token, valve.samples
    took, observe = [], valve.observe
    valve.observe = lambda tokens: took.append(tokens) or observe(tokens)
    for n in range(8):
        gen.insert([long_prompt(140, n)], max_tokens=[2])
        while gen._unprocessed_sequences or len(gen._prompt_batch) > 1:
            gen.next()
    gen.close()
    # 128 tokens of both rows join them, then 11 of each before the short leaves.
    assert took == [22] * 8 and valve.samples == before
    assert valve.bytes_per_token == alone


@pytest.mark.parametrize("returned", [False, True])
def test_the_memory_of_a_row_that_was_removed_is_free_at_once(returned):
    """MLX's own memory: the rows that stay and the caches that are handed out
    get buffers of their own layer by layer, not all beside the old ones."""
    gen = BatchGenerator(wide_llama(), prefill_slice=256, prefill_batch_size=4)
    prompts = [long_prompt(1000, n) for n in range(4)]
    uids = gen.insert(prompts, max_tokens=[2] * 4)
    while min(map(len, gen._prompt_batch.tokens), default=0) < 768:
        gen.next()
    mx.synchronize()
    held, layer = mx.get_active_memory(), gen._prompt_batch.prompt_cache[0].nbytes
    caches, gen.prefill_valve = {}, limited(5 * layer // 2)
    took = peak_of(
        lambda: caches.update(gen.remove(uids[:1], return_prompt_caches=returned))
    )
    assert took <= 5 * layer // 2 and len(caches) == returned
    caches.clear()
    gen.prefill_valve = None
    mx.synchronize()
    assert held - mx.get_active_memory() >= 0.24 * 8 * layer
    done = 0
    while done < 3:
        done += sum(r.finish_reason is not None for r in gen.next()[1])
    gen.close()


def test_a_long_prompt_goes_on_after_narrow_calls_beside_it_took_gigabytes():
    """Three short prompts each end with a call of 80 tokens that takes 2 GiB, a
    full one takes 1 MiB a token. With 700 MiB free the long prompt goes on, in
    calls that are cut, and with 50 MiB it waits."""
    mem = Memory(active=20 * GIB, free=64 * GIB, recommended=0)
    valve, calls = mem.valve(), []
    begin = valve.begin

    def takes(tokens):
        begin(tokens)
        calls.append(tokens)
        mem.peak = mem.active + (tokens * MIB if tokens >= 512 else 2 * GIB)

    valve.begin = takes
    gen = BatchGenerator(tiny_llama(), prefill_valve=valve, prefill_slice=512)
    gen.insert([long_prompt(12_000)], max_tokens=[2])
    for _ in range(4):
        gen.next()
    for n in range(3):
        gen.insert([long_prompt(512 + 41, n)], max_tokens=[2])
        while calls.count(80) == n:
            gen.next()
        while len(gen._generation_batch) or len(gen._prompt_batch) > 1:
            gen.next()
    assert calls.count(80) == 3
    calls.clear()
    mem.free = 700 * MIB
    valve.begin = lambda tokens: calls.append(tokens)
    for _ in range(4):
        gen.next()
    assert len(calls) == 4 and all(MIN_WIDTH <= width < 512 for width in calls)
    mem.free = 50 * MIB
    gen.next()
    assert len(calls) == 4 and gen.stalled_calls == 1
    gen.close()


def test_the_estimate_of_a_long_prompt_is_what_its_calls_take():
    """MLX's own memory: a long prompt alone, read in calls of 256 tokens. The
    price of a token stays near what the calls took, however long the prompt is,
    and the peak of /health stays the highest."""
    model = tiny_llama()
    PEAK.reset()
    took, valve = [], PrefillValve(free=lambda: 64 * GIB, recommended=0)
    observe = valve.observe

    def watched(tokens):
        took.append((mx.get_peak_memory() - valve._before) / tokens)
        observe(tokens)

    valve.observe = watched
    gen = BatchGenerator(model, prefill_valve=valve, prefill_slice=256)
    gen.insert([[1 + i % 40 for i in range(4000)]], max_tokens=[2])
    while not gen.next()[1]:
        pass
    gen.close()
    assert len(took) == valve.samples == 16
    # Loose: under load the peak of a call varies by half.
    assert took[-1] / 4 < valve.bytes_per_token < 4 * max(took)
    assert PEAK.highest() >= max(took[:-1]) * 256


def test_the_peak_of_health_outlives_that_of_a_call():
    PEAK.reset()
    big = mx.zeros((64, MIB), mx.uint8)
    mx.eval(big)
    del big
    PEAK.begin()
    assert mx.get_peak_memory() < 64 * MIB <= memory_snapshot()["peak"]
    PEAK.reset()
    assert memory_snapshot()["peak"] < 64 * MIB


def test_the_buffers_mlx_keeps_count_as_free_and_go_back_when_needed():
    mem = Memory(active=22 * GIB, free=200 * MIB, recommended=0, pool=5 * GIB)
    v = mem.valve()
    v.bytes_per_token = 4 * MIB
    # 40 tokens fit into what the system has free, 512 need the pool: it goes
    # back for the call that runs, not for the question.
    assert v.width(512) == v.peek(512) == 512 and mem.given_back == 0
    v.begin(40)
    assert mem.given_back == 0
    v.begin(512)
    assert mem.given_back == 1
    assert (mem.pool, mem.free) == (0, 5 * GIB + 200 * MIB)
    # What the pool held is not counted twice.
    assert v.width(2048) == 1280
    # The caches of a row that left are in the pool: the next one has them.
    mem.active, mem.pool, mem.free = 19 * GIB, 3 * GIB, 200 * MIB
    assert v.width(512) == 512


@pytest.mark.parametrize("free", [14 * GIB, None])
def test_the_pool_goes_back_under_the_limit_of_the_device_too(free):
    """The system has room for the call beside it, the device has not; or nobody
    knows what the system has."""
    mem = Memory(active=40 * GIB, pool=6 * GIB, free=free, recommended=48 * GIB)
    mem.give_back = lambda: setattr(mem, "given_back", mem.given_back + 1)
    v = mem.valve()
    v.bytes_per_token = 1.0 * GIB
    v.begin(2)
    assert mem.given_back == 0
    v.begin(3)
    assert mem.given_back == 1


def test_a_call_whose_peak_was_reset_teaches_nothing():
    """`POST /health/reset-peak` comes from another thread, at any time."""
    v = PrefillValve(free=lambda: GIB)
    for is_reset in (True, False):
        v.begin(512)
        mx.eval(mx.zeros(8 * MIB))
        if is_reset:
            PEAK.reset()
        held = mx.zeros(MIB)
        mx.eval(held)
        v.observe(512)
        assert v.samples == (not is_reset)
        del held


@pytest.mark.parametrize("prefill_slice, narrowest", [(32, 32), (512, MIN_WIDTH)])
def test_a_slice_below_the_narrowest_width_still_teaches(prefill_slice, narrowest):
    """With `--prefill-slice 32` every call is that narrow. What is left of a
    prompt behind them is no price there either."""
    from mlx_beam.engine import Engine

    v = Engine(tiny_llama(), prefill_slice=prefill_slice).prefill_valve
    # An engine that ended before, collected during a call, leaves no price.
    gc.collect()
    for tokens, samples in ((narrowest - 1, 0), (narrowest, 1), (3, 1)):
        # The GPU lets go of the buffer of the call before a moment after `eval`.
        mx.synchronize()
        v.begin(tokens)
        mx.eval(mx.zeros(MIB))
        v.observe(tokens)
        assert v.samples == samples


@pytest.mark.parametrize("ask", ["width", "make_room"])
def test_the_pool_goes_back_before_anything_is_given_up(ask):
    """The system may have more once it has the buffers back than the sum says."""

    class Shy(Memory):
        def give_back(self):
            self.free += 3 * self.pool
            self.pool, self.given_back = 0, self.given_back + 1

    mem = Shy(active=20 * GIB, pool=50 * MIB, free=0, recommended=0)
    v = mem.valve()
    v.bytes_per_token = 1.0 * MIB
    with v.round():
        # A query comes first and has the round's one fresh reading.
        assert v.peek(128) is None and mem.given_back == 0
        if ask == "width":
            assert v.width(128) == 128
        else:
            assert v.make_room([100 * MIB, 100 * MIB]) == 1
    assert mem.given_back == 1 and v.stalled_calls == 0


def test_the_codes_kept_for_a_prefix_count_as_memory():
    """An exact prefill holds them beside the prefix at model precision."""
    from mlx_beam.engine.kv import KVPolicy, for_prefill, for_store, make_request_cache

    policy = KVPolicy(bits=8, prefill="exact")
    cache = make_request_cache(tiny_llama(), policy)
    for layer in cache:
        layer.update_and_fetch(*[mx.ones((1, 2, 300, 64))] * 2)
    stored = for_store(cache)
    restored = for_prefill(stored, policy)
    plain = sum(c.keys.nbytes + c.values.nbytes for c in restored)
    codes = sum(c.nbytes for c in stored) * 300 // stored[0].keys[0].shape[2]
    assert sum(c.nbytes for c in restored) == plain + codes
    merged = [type(c).merge([c, copy.copy(c)]) for c in restored]
    assert sum(c.nbytes for c in merged) == 2 * (plain + codes)


def test_want_of_room_is_decided_by_a_fresh_reading():
    """A reading is good for a second. Before a round stalls, and an entry of
    the prompt cache goes for it, the valve reads again: once a round, for
    whichever question finds no room first."""
    for ask in ("peek", "width"):
        mem = Memory(active=22 * GIB, free=100 * MIB, recommended=0)
        v = mem.valve()
        v._clock = lambda: 10.0
        v.bytes_per_token = 4.0 * MIB
        assert getattr(v, ask)(512) is None
        mem.free = 14 * GIB  # another process ended
        assert getattr(v, ask)(512) == 512
    readings, free = [], v._free
    v._free = lambda: readings.append(1) or free()
    mem.free = 100 * MIB
    with v.round():
        assert v.width(8192) is not None and not readings
        v._total_cached = (10.0, 22 * GIB)
        assert v.width(4096) is None and v.peek(4096) is None and v.width(512) is None
    assert len(readings) == 1


def test_generator_stalls_the_prefill_round_and_resumes():
    """The generator asks the valve before every prefill call; a stalled
    round prefills nobody, and the request still completes once the valve
    lets it through - in the slices the valve allows."""
    model = tiny_hybrid()
    mem = Memory(active=1_000, peak=1_000, free=1_000_000)
    v = mem.valve()
    v.bytes_per_token = 1_000  # as if learned: a token costs a thousand
    gen = BatchGenerator(model, prefill_valve=v, prefill_slice=4, prefill_step_size=4)
    (uid,) = gen.insert([[3, 7, 11, 13, 5, 9, 2, 8]], max_tokens=[3])
    mem.free = 10  # nothing fits: the round stalls
    for _ in range(3):
        prompt_responses, generated = gen.next()
        assert not prompt_responses and not generated
    assert gen.stalled_calls == 3 and v.stalled_calls == 3
    mem.free = 1_000_000  # room again: the prefill goes on
    tokens = []
    for _ in range(40):
        _, generated = gen.next()
        tokens += [r.token for r in generated if r.uid == uid]
        if any(r.finish_reason for r in generated):
            break
    assert len(tokens) == 3 and v.shrunk_calls == 0
    gen.close()


def test_the_query_without_side_effects_answers_as_width_would():
    mem = Memory(active=1_000, peak=1_000, free=100_000, recommended=None)
    v = mem.valve()
    assert hasattr(v, "peek")  # the query is the fix
    assert v.peek(512) == 512  # nothing known: everything goes through
    v.bytes_per_token = 10.0
    mem.free = 3_000
    assert v.peek(2048) == 256 and v.peek(200) == 200
    mem.free = 500
    assert v.peek(2048) is None
    # Nothing counted, nothing recorded for observe: the call may never run.
    assert v.shrunk_calls == 0 and v.stalled_calls == 0
    assert v.last_width is None and v._before is None
    assert v.width(2048) is None and v.stalled_calls == 1


def test_a_round_answers_every_query_and_width_from_one_reading():
    """Inside `round()` what is held is read once: a rise between a query
    and the width leaves the width's answer as the query's, `observe` still
    measures the call over what was held when it ran, and the reading
    expires with the round, also one that ends early."""
    mem = Memory(active=1_000, peak=1_000, free=1_000_000, recommended=3_560)
    v = mem.valve()
    v.bytes_per_token = 10.0
    assert hasattr(v, "round")  # one reading a round is the fix
    with v.round():
        assert v.peek(256) == 256  # room for 2_560 bytes: 256 tokens
        mem.active = 3_000  # another thread allocated in between
        assert v.width(256) == 256 and v.peek(256) == 256
        assert v.stalled_calls == 0 and v.shrunk_calls == 0
        v.begin(256)
        mem.peak = 3_000 + 256 * 20
        v.observe(256)
    # The sample is the peak's rise over the 3_000 held when the call ran.
    assert v.bytes_per_token == 20 and v.samples == 1
    v.bytes_per_token = 12.5
    # Outside the round every reading is fresh: 560 bytes of room fit no
    # call of the narrowest width.
    assert v.width(256) is None and v.stalled_calls == 1
    mem.active = 1_000  # room for 2_560 bytes again: 204 tokens, 192 on the grid
    with pytest.raises(RuntimeError), v.round():
        assert v.peek(192) == 192
        raise RuntimeError("the round ends early")
    mem.active = 3_000
    assert v.peek(192) is None  # no reading left behind


def test_a_round_inside_a_round_is_a_part_of_it():
    """Rows park in the middle of a round, and their caches are copied in one of its
    own: the outer one goes on with what it read."""
    mem = Memory(active=1_000, free=1_000_000, recommended=3_560)
    v = mem.valve()
    v.bytes_per_token = 10.0
    with v.round():
        with v.round():
            assert v.peek(256) == 256
        mem.active = 3_000
        assert v.width(256) == 256
    assert v.width(256) is None


def test_a_stall_that_cannot_end_evicts_the_store_then_refuses_the_prompt(caplog):
    """Nobody decodes, the valve finds no room: first the store gives up
    its entries (memory the prefill may have), then the prompt, alone, is
    refused with a 400 instead of holding the worker for ever - and the
    engine goes on serving."""
    from mlx_beam.engine import ContextTooLong, Engine, GenerationRequest

    model = tiny_hybrid()
    with Engine(model, prefill_slice=2) as engine:
        # One entry in the store, to be given up first.
        list(engine.submit(GenerationRequest([3, 7, 11], max_tokens=2)))
        assert engine.prefix_store.describe()["entries"] == 1
        engine.prefill_valve = Stalled()
        engine._gen.prefill_valve = engine.prefill_valve
        stream = engine.submit(GenerationRequest(list(range(1, 40)), max_tokens=2))
        with pytest.raises(ContextTooLong, match="does not fit in memory"):
            for _ in stream:
                pass
        h = engine.health()
        assert h["alive"] and h["prefill_valve"]["refused"] == 1
        assert "refused a prompt" in caplog.text and "nothing free" in caplog.text
        assert engine.prefix_store.describe()["evicted_for_memory"] == 1
        assert engine.prefix_store.describe()["entries"] == 0
        # Room again: the next request runs.
        engine.prefill_valve = engine._gen.prefill_valve = PrefillValve(
            active=lambda: 0, peak=lambda: 0, free=lambda: None, recommended=0
        )
        assert len(list(engine.submit(GenerationRequest([3, 7], max_tokens=2)))) == 2


@pytest.mark.parametrize("entries", [0, 3])
def test_a_prompt_gets_the_buffer_pool_before_any_entry_goes(entries):
    """5 GiB in the pool of MLX, 200 MiB free, 4 MiB a token: the prompt runs,
    nothing stalls, and the prompt cache keeps its entries."""
    from mlx_beam.engine import Engine, GenerationRequest

    mem = Memory(active=22 * GIB, free=200 * MIB, recommended=0, pool=5 * GIB)
    with Engine(tiny_hybrid(), prefill_slice=64) as engine:
        for n in range(entries):
            list(engine.submit(GenerationRequest([n + 1, 7, 11], max_tokens=2)))
        valve = mem.valve()
        valve.bytes_per_token = 4.0 * MIB
        engine.prefill_valve = engine._gen.prefill_valve = valve
        out = list(engine.submit(GenerationRequest(list(range(1, 60)), max_tokens=2)))
        h = engine.health()
    assert len(out) == 2 and mem.given_back == 1
    assert h["prefill_valve"]["refused"] == h["prefill_valve"]["stalled_calls"] == 0
    assert h["prompt_cache"]["evicted_for_memory"] == 0


def test_eviction_ends_as_soon_as_the_prompt_fits(monkeypatch):
    """Each entry gives 100 MiB to the pool, a prompt of 60 tokens needs 240:
    with 100 free, two of the four go."""
    from mlx_beam.engine import Engine, GenerationRequest

    mem = Memory(active=22 * GIB, free=100 * MIB, recommended=0)
    with Engine(tiny_hybrid(), prefill_slice=64) as engine:
        for n in range(4):
            list(engine.submit(GenerationRequest([n + 1, 7, 11], max_tokens=2)))
        valve = mem.valve()
        valve.bytes_per_token = 4.0 * MIB
        evict = engine.prefix_store.evict_one

        def evict_one():
            mem.active, mem.pool = mem.active - 100 * MIB, mem.pool + 100 * MIB
            return evict()

        monkeypatch.setattr(engine.prefix_store, "evict_one", evict_one)
        engine.prefill_valve = engine._gen.prefill_valve = valve
        out = list(engine.submit(GenerationRequest(list(range(1, 60)), max_tokens=2)))
        h = engine.health()
    assert len(out) == 2 and h["prefill_valve"]["refused"] == 0
    assert h["prompt_cache"]["evicted_for_memory"] == 2


class Armed(Stalled):
    """Lets every width through until a request decodes; from then on it
    finds no room and notes, per `width()` call, whether something was
    decoding and how many entries the store held. Every call waits for
    `gate`: the test opens it once both requests are submitted, so the
    second is in the engine before the first has prefilled."""

    def __init__(self, engine):
        self.engine = engine
        self.armed = False
        self.calls = []
        self.gate = threading.Event()

    def width(self, wanted):
        assert self.gate.wait(10), "the gate was never opened"
        gen = self.engine._gen
        if not self.armed and len(gen._generation_batch) == 0:
            return wanted
        self.armed = True
        self.calls.append(
            (len(gen._generation_batch) > 0, len(self.engine.prefix_store))
        )
        return super().width(wanted)


def test_a_valve_stall_is_refused_only_after_the_last_decode_and_a_failed_prefill(
    monkeypatch,
):
    """Rounds stalled beside a decode, or rounds that free a store entry,
    do not count towards the refusal: the refusal comes only after the
    last decode has ended, its entry has been given up, and STALL_ROUNDS
    prefill attempts failed with nothing decoding and the store empty -
    never before a prefill call has seen the memory the finished request
    frees."""
    from mlx_beam.engine import ContextTooLong, Engine, GenerationRequest
    from mlx_beam.engine.core import STALL_ROUNDS

    # A try behind every step, however long the machine takes for one.
    monkeypatch.setattr("mlx_beam.engine.core.STALL_SLEEP_S", 0)
    model = tiny_hybrid()
    with Engine(model, prefill_slice=2, prompt_concurrency=1) as engine:
        list(engine.submit(GenerationRequest([3, 7, 11], max_tokens=2)))
        assert engine.prefix_store.describe()["entries"] == 1
        valve = Armed(engine)
        engine.prefill_valve = engine._gen.prefill_valve = valve
        # One prompt at a time, and the valve waits for both submits: the
        # second is admitted once the first has left the prompt batch, so
        # its attempts run beside the first's decode, then after it.
        first = engine.submit(GenerationRequest([5, 9, 13, 17, 19], max_tokens=20))
        second = engine.submit(GenerationRequest(list(range(1, 40)), max_tokens=2))
        valve.gate.set()
        assert len(list(first)) == 20
        with pytest.raises(ContextTooLong, match="does not fit in memory"):
            for _ in second:
                pass
        assert engine.health()["prefill_valve"]["refused"] == 1
    decoding = [i for i, (busy, _) in enumerate(valve.calls) if busy]
    # The second prompt stalled beside the first's decode for more than
    # STALL_ROUNDS attempts and was not refused there.
    assert len(decoding) > STALL_ROUNDS
    tail = valve.calls[decoding[-1] + 1 :]
    # After the last decode: the stalled rounds first give up what it left
    # in the store, then exactly STALL_ROUNDS attempts with nothing
    # decoding and the store empty precede the refusal.
    assert all(entries > 0 for _, entries in tail[:-STALL_ROUNDS])
    assert tail[-STALL_ROUNDS:] == [(False, 0)] * STALL_ROUNDS


def test_the_log_names_what_a_refusal_rests_on():
    mem = Memory(active=70 * GIB, free=15 * GIB, pool=5 * GIB, recommended=71 * GIB)
    v = mem.valve()
    v.bytes_per_token = 4.0 * MIB
    assert v.reading() == (
        "70.00 GiB held, 20.00 GiB free with the buffers MLX keeps, limit of the "
        "device 71.00 GiB, 256 MiB estimated for 64 tokens"
    )

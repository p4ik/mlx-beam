"""The limits of a GPU command buffer: those of the model family while a decode
step runs over a KV cache that is not too large for them, else MLX's."""

from contextlib import contextmanager
from dataclasses import replace

import mlx.core as mx
import pytest

from mlx_beam import families
from mlx_beam._vendor.mlx_lm.generate import GenerationBatch
from mlx_beam.engine import Engine, GenerationRequest
from mlx_beam.engine.decode_buffer import LIMITS, DecodeBuffers
from mlx_beam.engine.layout import text_model
from mlx_beam.engine.speculative import SpeculativeGenerationBatch
from tests.test_engine import collect, tiny_hybrid
from tests.test_quantized_kv import tiny_llama
from tests.test_speculative import (
    OracleProposer,
    plain_transcript,
    run_speculative,
    submit_together,
    tiny_qwen35,
)

OURS = (210, 220)
FAMILY = families.DecodeBuffer(operations=210, elements=220, kv_bytes=1 << 30)


@pytest.fixture(autouse=True)
def no_limits_in_the_environment(monkeypatch):
    for name in LIMITS:
        monkeypatch.delenv(name, raising=False)


def described(engine):
    told = engine.health()["batching"]["decode_buffer"]
    return [(told[name]["value"], told[name]["source"]) for name in LIMITS]


def record(monkeypatch, model):
    """Whether a decode step runs, the width and the limits of every call, None
    outside of a scope: MLX 0.33 keeps what is read before its first work."""
    calls, stepping, scopes = [], [], [None]
    scoped_update = mx.config.scoped_update

    @contextmanager
    def scoped(**limits):
        with scoped_update(**limits):
            scopes.append(tuple(mx.config.get(name, -1) for name in limits))
            try:
                yield
            finally:
                scopes.pop()

    trunk = type(text_model(model).inner)
    forward = trunk.__call__

    def wrapped(step):
        def next_step(self):
            stepping.append(True)
            try:
                return step(self)
            finally:
                stepping.pop()

        return next_step

    def call(self, inputs, *args, **kwargs):
        calls.append((bool(stepping), inputs.shape[1], scopes[-1]))
        return forward(self, inputs, *args, **kwargs)

    for batch in (GenerationBatch, SpeculativeGenerationBatch):
        monkeypatch.setattr(batch, "next", wrapped(batch.next))
    monkeypatch.setattr(trunk, "__call__", call)
    monkeypatch.setattr(mx.config, "scoped_update", scoped)
    return calls


def check(calls):
    assert {lim for stepping, _, lim in calls if stepping} == {OURS}
    assert {lim for stepping, _, lim in calls if not stepping} == {None}
    assert max(width for stepping, width, _ in calls if not stepping) > 1


def answers(engine):
    """Three of them: the second prompt is read while the first answer is
    written, the third after both."""
    first = engine.submit(GenerationRequest([3, 7, 11, 5], max_tokens=40))
    begun = [next(iter(first)).token]
    second = engine.submit(GenerationRequest(list(range(1, 30)), max_tokens=9))
    told = [begun + collect(first), collect(second)]
    third = GenerationRequest(list(range(2, 30)), max_tokens=5)
    return [*told, collect(engine.submit(third))]


def test_the_limits_hold_in_a_decode_step_and_nowhere_else(monkeypatch):
    model = tiny_hybrid()
    with Engine(model, prefill_slice=4) as engine:
        plain = answers(engine)
    calls = record(monkeypatch, model)
    with Engine(model, prefill_slice=4, decode_buffer=FAMILY) as engine:
        assert described(engine) == [(210, "model family"), (220, "model family")]
        assert answers(engine) == plain
    check(calls)


def test_the_limits_hold_in_a_verify_cycle(monkeypatch):
    model = tiny_qwen35()
    calls = record(monkeypatch, model)
    oracle = OracleProposer(lambda call: 2)
    engine = run_speculative(model, oracle, decode_buffer=FAMILY)
    truth = plain_transcript(model, [3, 7, 11, 5], 20)
    with engine:
        engine.speculator.regulator.fixed = 3
        oracle.start(truth)
        calls.clear()  # of the plain runs and of the warm-up
        request = GenerationRequest([3, 7, 11, 5], max_tokens=20)
        assert collect(engine.submit(request)) == truth
    check(calls)
    assert any(stepping and width > 1 for stepping, width, _ in calls)


def test_a_family_that_names_none_keeps_those_of_mlx(monkeypatch):
    model = tiny_hybrid()
    calls = record(monkeypatch, model)
    with Engine(model) as engine:
        told = described(engine)
        collect(engine.submit(GenerationRequest([3, 7, 11, 5], max_tokens=20)))
    assert {lim for _, _, lim in calls} == {None}
    assert told == [(None, "mlx")] * 2


def test_a_larger_cache_gets_the_limits_of_mlx(monkeypatch):
    """The caches of all rows count: one row has room for 256 tokens in it, then
    for 512, and two rows have twice as much from the start."""
    model = tiny_llama()
    calls = record(monkeypatch, model)

    def steps():
        return [lim == OURS for stepping, _, lim in calls if stepping]

    with Engine(model) as engine:
        collect(engine.submit(GenerationRequest([3, 7, 11, 5], max_tokens=2)))
        [(_, entry)] = engine.prefix_store.entries()
        token = entry.nbytes // entry.length
    family = replace(FAMILY, kv_bytes=256 * token)
    with Engine(model, decode_buffer=family) as engine:
        calls.clear()
        collect(engine.submit(GenerationRequest([3, 7, 11, 5], max_tokens=300)))
        assert described(engine) == [(None, "mlx")] * 2
        ours = steps().count(True)
        assert steps() == [True] * ours + [False] * (len(steps()) - ours)
        assert 250 < ours < 257 and len(steps()) > 290
        calls.clear()
        # Neither is in the prompt cache: they start together and end together.
        requests = [GenerationRequest([n, 7, 11, 5], max_tokens=20) for n in (4, 6)]
        for stream in submit_together(engine, requests):
            collect(stream)
        assert not any(steps())
        # The next small cache has the family's again.
        collect(engine.submit(GenerationRequest([9, 7, 11, 5], max_tokens=5)))
        assert described(engine) == [(210, "model family"), (220, "model family")]
        told = engine.health()["batching"]["decode_buffer"]
        assert told["family_up_to_kv_bytes"] == family.kv_bytes


def test_a_limit_from_the_environment_stands(monkeypatch):
    """At any size, also where the family names the other one only."""
    ops, elements = LIMITS
    monkeypatch.setenv(ops, "77")
    buffers = DecodeBuffers(FAMILY)
    assert buffers(1 << 30) == {elements: 220}
    assert buffers.describe() == {
        ops: {"value": 77, "source": "environment"},
        elements: {"value": 220, "source": "model family"},
        "family_up_to_kv_bytes": 1 << 30,
    }
    assert buffers((1 << 30) + 1) == {}
    assert buffers.describe()[ops] == {"value": 77, "source": "environment"}
    assert DecodeBuffers(None).is_mlx
    monkeypatch.setenv(elements, "88")
    buffers = DecodeBuffers(FAMILY)
    assert buffers.is_mlx and buffers.describe()["family_up_to_kv_bytes"] is None


@pytest.mark.parametrize("text", ["", "abc", "100abc", "1_000", "-1", "2147483648"])
def test_a_limit_that_mlx_reads_as_another_number_is_refused(text, monkeypatch):
    """MLX takes what a text begins with, 0 for none, and 32 bits of it."""
    monkeypatch.setenv(LIMITS[1], text)
    said = None
    try:
        DecodeBuffers(None)
    except ValueError as error:
        said = str(error)
    assert said == f"{LIMITS[1]} must be a whole number below 2**31, not {text!r}"


def test_only_families_that_were_measured_name_limits():
    named = {
        t
        for t in ("qwen4_moe", "glm4_moe_lite", "gpt_oss", "gemma4", "qwen3_5", None)
        if (family := families.by_model_type(t)) and family.decode_buffer
    }
    assert named == {"qwen4_moe", "glm4_moe_lite"}

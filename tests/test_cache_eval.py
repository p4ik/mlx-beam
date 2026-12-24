"""No step leaves the state of the cache lazy. A lazy array holds the arrays it
is made of, so a state that is assigned step by step and never asked for keeps
a buffer per step alive, until Metal's limit on their number ends the process
(mlx-lm #1332, #1845)."""

import mlx.core as mx
import pytest

from mlx_beam._vendor.mlx_lm.generate import GenerationBatch
from mlx_beam.engine import Engine, GenerationRequest, KVPolicy
from mlx_beam.engine.speculative import SpeculativeGenerationBatch
from tests.test_engine import tiny_hybrid_q
from tests.test_model_classes import tiny
from tests.test_quantized_kv import tiny_llama
from tests.test_qwen4_moe import tiny as tiny_qwen4
from tests.test_speculative import (
    OracleProposer,
    collect,
    plain_transcript,
    run_speculative,
)

STEPS = 300
KINDS = {
    "full": (tiny_llama, None),
    "window": (lambda: tiny("muse_glimmer"), None),
    "recurrent": (tiny_hybrid_q, None),
    "cache_list": (tiny_qwen4, None),
    "quantized": (tiny_llama, KVPolicy(bits=8, prefill="exact")),
    "quantized_prefill": (tiny_llama, KVPolicy(bits=8, prefill="quantized")),
}


def arrays(value):
    """Every array a cache holds, the offsets of its rows too: found here, not
    by the function under test."""
    if isinstance(value, mx.array):
        return [value]
    if isinstance(value, dict):
        value = list(value.values())
    elif hasattr(value, "__dict__"):
        value = list(vars(value).values())
    return (
        [a for v in value for a in arrays(v)] if isinstance(value, list | tuple) else []
    )


# No proposer; plain steps beside one; cycles.
@pytest.mark.parametrize("depth", [None, 0, 3])
def test_a_step_waits_for_no_cache(depth, monkeypatch):
    """What it evaluates and waits for is the step before, in a cycle the tokens
    of its own."""
    model, waited, prompt = tiny_hybrid_q(), [], [3, 7, 11]
    truth = plain_transcript(model, prompt, 80)
    oracle = OracleProposer(lambda call: call % 4)
    engine = Engine(model) if depth is None else run_speculative(model, oracle)
    evaluate = mx.eval

    def watched(*asked):
        batch = engine._gen._generation_batch
        held = {id(a) for a in arrays(batch.prompt_cache)}
        waited.append(any(id(a) in held for a in arrays(list(asked))))
        evaluate(*asked)

    with engine:
        if depth is not None:
            engine.speculator.regulator.fixed = depth
            oracle.start(truth)
            before = engine.speculator.cycles
        monkeypatch.setattr(mx, "eval", watched)
        collect(engine.submit(GenerationRequest(prompt, max_tokens=80)))
        monkeypatch.undo()
        if depth is not None:
            assert (engine.speculator.cycles - before > 20) == (depth > 0)
    # At the end the cache of the answer is made whole for the store.
    steps = 25 if depth else 70
    assert len(waited) > steps and not any(waited[:steps])


# No proposer; plain steps beside one; cycles.
@pytest.mark.parametrize("depth", [None, 0, 3])
@pytest.mark.parametrize("kind", KINDS)
def test_every_step_sends_the_whole_cache_off(kind, depth, tmp_path, monkeypatch):
    build, policy = KINDS[kind]
    model = build()
    left = []

    def watched(cls):
        step = cls.next

        def next(self):
            rows = list(self.uids)
            out = step(self)
            if rows == self.uids and rows:
                graph = tmp_path / "graph.dot"
                mx.export_to_dot(str(graph), *arrays(self.prompt_cache))
                # One rectangle per operation nobody has asked for yet.
                left.append(graph.read_text().count("shape=rectangle"))
            return out

        monkeypatch.setattr(cls, "next", next)

    request = GenerationRequest([3, 7, 11, 13], max_tokens=STEPS)
    if depth is not None:
        with Engine(model, kv_policy=policy) as engine:
            truth = collect(engine.submit(request))
        # Cycles that keep some drafts, all and none: rolled back and not.
        oracle = OracleProposer(lambda call: call % 4)
        engine = run_speculative(model, oracle, kv_policy=policy)
        watched(SpeculativeGenerationBatch)
        with engine:
            engine.speculator.regulator.fixed = depth
            left.clear()
            oracle.start(truth)
            before = engine.speculator.describe()["cycles"]
            out = collect(engine.submit(request))
            cycles = engine.speculator.describe()["cycles"] - before
        assert cycles > 100 if depth else cycles == 0
    else:
        watched(GenerationBatch)
        with Engine(model, kv_policy=policy) as engine:
            left.clear()
            out = collect(engine.submit(request))
    assert len(out) == STEPS and len(left) > 100
    assert max(left) == 0

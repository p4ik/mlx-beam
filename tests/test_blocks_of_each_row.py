"""MiniMax M3 picks the keys it reads in blocks. In a batch each row has the blocks it has
alone, from its first token on, whatever padding stands before it."""

import mlx.core as mx
import pytest

from mlx_beam._vendor.mlx_lm.generate import BatchGenerator, _merge_caches
from mlx_beam._vendor.mlx_lm.models import minimax_m3_vl
from mlx_beam._vendor.mlx_lm.models.cache import make_prompt_cache
from mlx_beam.engine import GenerationRequest, KVPolicy
from mlx_beam.engine.kv import kv_exceptions
from mlx_beam.engine.speculative import arm, take_back
from tests.test_engine import persistent_engine, wait_loaded
from tests.test_model_classes_text import TEXT
from tests.test_speculative import submit_together

TOKENS = [3 + (i * 7) % 50 for i in range(60)]
# Other blocks move an answer by 0.1 to 1; a batch rounds by 1e-6 (2027-01-01, M5
# Ultra, on the CPU).
ROUNDING = 1e-4
# With bits that rounding can move a code: 3e-4 here, on the same CPU.
MOVED_CODE = 0.02


def tiny(**text):
    """Blocks of four keys. By default a query reads two: the best and its own."""
    config = TEXT["minimax_m3_vl"][1]
    config = dict(config, text_config=dict(config["text_config"], **text))
    mx.random.seed(0)
    model = minimax_m3_vl.Model(minimax_m3_vl.ModelArgs.from_dict(config))
    mx.eval(model.parameters())
    return model.eval()


def after(model, tokens):
    cache = make_prompt_cache(model)
    mx.eval(model(mx.array([tokens]), cache=cache))
    return cache


def assert_rows_as_alone(model, rows, alone, batch, widths=(1, 4, 1)):
    """`rows`: the tokens that come next, for each row of the batch."""
    at = 0
    for width in widths:
        new = [row[at : at + width] for row in rows]
        got = model(mx.array(new), cache=batch)
        for i, tokens in enumerate(new):
            want = model(mx.array([tokens]), cache=alone[i])
            assert mx.allclose(got[i : i + 1], want, atol=ROUNDING), (i, width)
        at += width


@pytest.mark.parametrize("local, picked", [(1, 2), (2, 3), (0, 2)])
@pytest.mark.parametrize("padding", [1, 2, 3, 4, 5, 9])
def test_a_padded_row_reads_the_blocks_it_reads_alone(padding, local, picked):
    model = tiny(index_local_blocks=local, index_topk_blocks=picked)
    lengths = (30 - padding, 30, 30 - 2 * padding)
    alone, single = ([after(model, TOKENS[:n]) for n in lengths] for _ in range(2))
    rows = [TOKENS[n : n + 6] for n in lengths]
    assert_rows_as_alone(model, rows, alone, _merge_caches(single))


@pytest.mark.parametrize("longer", range(9, 17))
def test_a_block_of_padding_takes_no_place(longer):
    """The own block and the one before it come first, and only one is read. Behind the
    padding the row has a single block, which it reads alone."""
    model = tiny(index_local_blocks=2, index_topk_blocks=1)
    alone, single = ([after(model, TOKENS[:n]) for n in (3, longer)] for _ in range(2))
    new = mx.array([[5], [6]])
    got, want = model(new, cache=_merge_caches(single)), model(new[:1], cache=alone[0])
    assert mx.allclose(got[:1], want, atol=ROUNDING)


@pytest.mark.parametrize("width", [1, 4, 9])
def test_a_batch_of_one_picks_bit_for_bit_what_the_row_picks_alone(width, monkeypatch):
    model, picks = tiny(), []
    pick = minimax_m3_vl.layers.Attention._block_mask

    def spy(*args):
        picks.append(pick(*args))
        return picks[-1]

    monkeypatch.setattr(minimax_m3_vl.layers.Attention, "_block_mask", spy)
    alone, batch = after(model, TOKENS[:30]), _merge_caches([after(model, TOKENS[:30])])
    picks.clear()
    for cache in (alone, batch):
        mx.eval(model(mx.array([TOKENS[30 : 30 + width]]), cache=cache))
    assert len(picks) == 2 and mx.array_equal(*picks) and not picks[0].all()


def test_a_prompt_read_beside_a_longer_one_picks_its_own_blocks():
    """The rows are padded before their first token is read."""
    model, lengths = tiny(), (21, 30)
    batch = _merge_caches([make_prompt_cache(model) for _ in lengths])
    padding = [max(lengths) - n for n in lengths]
    for c in batch:
        c.prepare(left_padding=padding)
    rows = [[0] * p + TOKENS[:n] for p, n in zip(padding, lengths, strict=True)]
    got = model(mx.array(rows), cache=batch)
    for i, n in enumerate(lengths):
        want = model(mx.array([TOKENS[:n]]), cache=make_prompt_cache(model))
        assert mx.allclose(got[i, padding[i] :], want[0], atol=ROUNDING)


def test_rows_that_keep_a_part_of_a_block_go_on_as_alone():
    """Of four tokens the rows keep one, three and two: their padding changes."""
    model, lengths, keep = tiny(), (17, 22, 27), (1, 3, 2)
    batch = _merge_caches([after(model, TOKENS[:n]) for n in lengths])
    _, windows = arm(batch)
    mx.eval(model(mx.array([TOKENS[n : n + 4] for n in lengths]), cache=batch))
    take_back(batch, windows, list(keep), 4)
    ends = [n + k for n, k in zip(lengths, keep, strict=True)]
    alone = [after(model, TOKENS[:n]) for n in ends]
    assert_rows_as_alone(model, [TOKENS[n : n + 6] for n in ends], alone, batch)


def answers(model, prompts, joins=None, leaves=None):
    """The log probabilities of each prompt's answer, and the most rows of a step that
    has the last. `joins`: one more prompt, from the sixth step on. `leaves`: the row that is
    cancelled then."""
    gen = BatchGenerator(
        model, max_tokens=30, stop_tokens=[], prefill_slice=4, decode_share=0
    )
    uids, seen, steps = gen.insert(prompts), {}, []
    for _ in range(90):
        if joins and len(seen.get(uids[0], ())) == 6:
            gen.remove([uids[leaves]])
            uids += gen.insert([joins])
            joins = None
        steps.append(gen.next()[1])
        for r in steps[-1]:
            seen.setdefault(r.uid, []).append(r.logprobs)
    gen.close()
    most = max(len(s) for s in steps if uids[-1] in {r.uid for r in s})
    return [seen[uid] for uid in uids], most


@pytest.mark.parametrize("leaves", [0, 1, 2])
def test_rows_that_join_and_leave_answer_as_alone(leaves):
    model = tiny()
    prompts, late = [TOKENS[:33], TOKENS[5:27], TOKENS[2:31]], TOKENS[9:32]
    together, rows = answers(model, prompts, joins=late, leaves=leaves)
    assert rows == 3  # The late one and the two that stay.
    for prompt, got in zip([*prompts, late], together, strict=True):
        [want], _ = answers(model, [prompt])
        for a, b in zip(got, want, strict=False):
            assert mx.allclose(a, b, atol=ROUNDING)
    assert [len(a) == 30 for a in together] == [i != leaves for i in range(4)]


@pytest.mark.parametrize("restarts", [False, True], ids=["memory", "disk"])
@pytest.mark.parametrize(
    "bits, prefill", [(None, "exact"), (8, "exact"), (8, "quantized")]
)
def test_requests_together_answer_as_alone_and_from_the_prompt_cache(
    bits, prefill, restarts, tmp_path
):
    """Three requests of unequal length, then the next turn of each."""
    model = tiny(head_dim=32)
    if bits and (excepted := kv_exceptions(model)):
        pytest.skip(f"the model takes no bits: {excepted[0]['reason']}")
    policy = KVPolicy(bits=bits, group_size=32, prefill=prefill)
    prompts = [TOKENS[:33], TOKENS[5:27], TOKENS[2:31]]
    ends = [TOKENS[40:46], TOKENS[30:37], TOKENS[50:53]]

    def engine(folder):
        return persistent_engine(model, tmp_path / folder, kv_policy=policy)

    def ask(engine, prompts, at_once):
        """Each answer, its log probabilities, and how much the prompt cache had."""
        wait_loaded(engine)
        requests = [GenerationRequest(p, 8, top_logprobs=64) for p in prompts]
        groups = [requests] if at_once else [[r] for r in requests]
        answers = []
        for group in groups:
            streams = submit_together(engine, group)
            for stream, events in zip(streams, map(list, streams), strict=True):
                logs = [log for e in events for _, log in sorted(e.top_logprobs)]
                answers.append(([e.token for e in events], logs, stream.prompt_cached))
        return answers

    with engine("alone") as one:
        first = ask(one, prompts, at_once=False)
        turns = [p + a[0] + e for p, a, e in zip(prompts, first, ends, strict=True)]
        second = ask(one, turns, at_once=False)
    with engine("together") as several:
        got = ask(several, prompts, at_once=True)
        if not restarts:
            got += ask(several, turns, at_once=True)
    if restarts:
        with engine("together") as several:
            got += ask(several, turns, at_once=True)
    for a, b in zip(got, first + second, strict=True):
        assert a[0] == b[0] and a[2] == b[2]
        assert a[1] == pytest.approx(b[1], abs=MOVED_CODE if bits else ROUNDING)
    assert [a[2] for a in got[3:]] == [len(p) + 8 for p in prompts]

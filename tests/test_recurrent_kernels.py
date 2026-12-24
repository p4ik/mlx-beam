"""Metal kernels that split a recurrent state over 32 lanes carry only a size
that 32 divides. With any other size the state must take the plain
operations: the tokens a model wrote go through the kernel one by one, the
same tokens in a new prompt do not, and both must leave the same state."""

import importlib
from types import SimpleNamespace

import mlx.core as mx
import pytest

from mlx_beam._vendor.mlx_lm.layers import recurrent
from mlx_beam._vendor.mlx_lm.models.rwkv7 import layers as rwkv7
from mlx_beam._vendor.mlx_lm.models.rwkv7.config import ModelArgs as Rwkv7Args
from mlx_beam.engine import Engine, GenerationRequest
from tests.test_engine import PLAMO2
from tests.test_model_classes import CLASSES

LANES = 32
# Log probabilities: Metal rounds by up to 0.0067 here, a state cut by the lanes
# is 0.3 or more away (2026-12-24, M5 Ultra).
TOLERANCE = 0.02
# One step, relative: up to 0.0018 over 8 seeds, a cut state 0.068 or more
# (2026-12-24, M5 Ultra).
ROUNDING = 0.01
ON_GPU = mx.default_device() == mx.gpu and mx.metal.is_available()


class WithMetal:
    """`mlx.core` as a module sees it on a machine with Metal."""

    default_device = staticmethod(lambda: mx.gpu)
    metal = SimpleNamespace(is_available=lambda: True)

    def __getattr__(self, name):
        return getattr(mx, name)


def scan_in_float32(x, A_log, B, C, D, dt, state):
    """One step as the authors' code has it: every entry of the state decays
    and takes its part of the input."""
    B, C = (mx.repeat(a[:, 0], x.shape[2] // a.shape[2], axis=1) for a in (B, C))
    x, dt = x[:, 0], dt[:, 0]
    decay = mx.exp(-mx.exp(A_log) * dt)[..., None, None]
    state = decay * state + (dt[..., None] * x)[..., None] * B[:, :, None, :]
    y = (state * C[:, :, None, :]).sum(-1) + x * D[None, :, None]
    return y[:, None], state


def wkv7_in_float32(r, w, k, v, a, b, state):
    """The RWKV-7 recurrence, token by token. Without a matrix product, which
    MLX rounds to fewer bits on an M5."""
    ys = []
    for t in range(r.shape[1]):
        r_, w_, k_, a_, b_ = (x[:, t, :, None, :] for x in (r, w, k, a, b))
        read = (state * a_).sum(-1, keepdims=True)
        state = state * w_ + v[:, t, :, :, None] * k_ + read * b_
        ys.append((state * r_).sum(-1))
    return mx.stack(ys, axis=1), state


def lanes_of(size):
    return LANES * (size // LANES)


def padded(state, size):
    return mx.pad(state, [(0, 0)] * (state.ndim - 1) + [(0, size - state.shape[-1])])


def ssm_kernel_on_cpu(x, A_log, B, C, D, dt, state):
    """The entries that the lanes of the Metal kernel reach. Metal leaves the
    others unwritten; here they are zero."""
    n = lanes_of(state.shape[-1])
    y, new = scan_in_float32(x, A_log, B[..., :n], C[..., :n], D, dt, state[..., :n])
    return y, padded(new, state.shape[-1])


def wkv7_kernel_on_cpu(r, w, k, v, a, b, state):
    n = lanes_of(state.shape[-1])
    r, w, k, a, b, reached = (x[..., :n] for x in (r, w, k, a, b, state))
    y, new = wkv7_in_float32(r, w, k, v, a, b, reached)
    return y, padded(new, state.shape[-1])


@pytest.fixture
def kernel_sizes(monkeypatch):
    """The state size of every kernel call: of the Metal kernels where there
    are any, else of their sums on the CPU."""
    sizes = []

    def recorded(kernel):
        def call(*args):
            sizes.append(args[-1].shape[-1])
            return kernel(*args)

        return call

    for module, name, on_cpu in (
        (recurrent, "ssm_update_kernel", ssm_kernel_on_cpu),
        (rwkv7, "wkv7_kernel", wkv7_kernel_on_cpu),
    ):
        kernel = getattr(module, name) if ON_GPU else on_cpu
        monkeypatch.setattr(module, name, recorded(kernel))
        if not ON_GPU:
            monkeypatch.setattr(module, "mx", WithMetal())
    return sizes


def expected_sizes(size):
    """A size that the lanes carry stays on the kernel, which is the faster way."""
    return {size} if size % LANES == 0 else set()


FAMILIES = {
    "falcon_h1": lambda size: dict(
        model_type="falcon_h1",
        hidden_size=64,
        num_hidden_layers=3,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=32,
        intermediate_size=128,
        vocab_size=64,
        mamba_d_ssm=64,
        mamba_n_heads=4,
        mamba_d_head=16,
        mamba_n_groups=2,
        mamba_d_state=size,
        mamba_rms_norm=True,
        # The defaults belong to trained weights and flatten random ones.
        lm_head_multiplier=1.0,
        embedding_multiplier=1.0,
        ssm_out_multiplier=1.0,
        mlp_multipliers=[1.0, 1.0],
    ),
    # Without experts: rounding alone can give a token another one.
    "granitemoehybrid": lambda size: dict(
        CLASSES["granitemoehybrid"]["cfg"],
        num_local_experts=0,
        num_experts_per_tok=0,
        mamba_d_state=size,
    ),
    "mamba2": lambda size: dict(
        model_type="mamba2",
        num_heads=4,
        head_dim=32,
        vocab_size=64,
        hidden_size=64,
        intermediate_size=128,
        state_size=size,
        num_hidden_layers=3,
        layer_norm_epsilon=1e-5,
        conv_kernel=4,
        n_groups=2,
        use_bias=False,
        use_conv_bias=True,
        tie_word_embeddings=True,
        time_step_limit=(0.0, float("inf")),
        time_step_rank="auto",
    ),
    "nemotron_h": lambda size: dict(
        model_type="nemotron_h",
        vocab_size=64,
        hidden_size=64,
        intermediate_size=128,
        max_position_embeddings=512,
        num_attention_heads=2,
        num_key_value_heads=1,
        attention_bias=False,
        mamba_num_heads=4,
        mamba_head_dim=32,
        mamba_proj_bias=False,
        ssm_state_size=size,
        conv_kernel=4,
        n_groups=2,
        mlp_bias=False,
        layer_norm_epsilon=1e-5,
        use_bias=False,
        use_conv_bias=True,
        num_hidden_layers=4,
        hybrid_override_pattern=["M", "*", "M", "-"],
    ),
    "plamo2": lambda size: dict(PLAMO2, mamba_d_state=size),
}


def tiny(name, size):
    module = importlib.import_module(f"mlx_beam._vendor.mlx_lm.models.{name}")
    mx.random.seed(0)
    model = module.Model(module.ModelArgs.from_dict(FAMILIES[name](size)))
    for _, layer in model.named_modules():
        if hasattr(layer, "dt_bias"):
            # Time steps of about 0.1 and no way past the state: the answer
            # rests on what the state holds of the tokens before.
            layer.dt_bias = mx.full(layer.dt_bias.shape, -2.25)
            layer.D = mx.zeros(layer.D.shape)
    mx.eval(model.parameters())
    return model


def answer(engine, prompt):
    stream = engine.submit(GenerationRequest(prompt, max_tokens=12))
    events = list(stream)
    return [e.token for e in events], [e.logprob for e in events], stream.prompt_cached


@pytest.mark.parametrize("size", [48, 64])
@pytest.mark.parametrize("name", list(FAMILIES))
def test_an_answer_is_the_same_with_and_without_a_cache_hit(name, size, kernel_sizes):
    model = tiny(name, size)
    first = [1 + (i * 7) % 60 for i in range(40)]
    with Engine(model) as engine:
        follow = first + answer(engine, first)[0] + [5, 9, 2]
        tokens, logprobs, cached = answer(engine, follow)
    with Engine(model) as engine:
        want_tokens, want_logprobs, uncached = answer(engine, follow)
    assert cached > len(first) and uncached == 0
    assert logprobs == pytest.approx(want_logprobs, abs=TOLERANCE)
    assert tokens == want_tokens
    assert set(kernel_sizes) == expected_sizes(size)


SIZES = [8, 31, 32, 48, 64, 96, 100, 256]


def apart(got, want):
    """The largest difference, as a part of the largest value."""
    return (mx.abs(got.reshape(want.shape) - want).max() / mx.abs(want).max()).item()


@pytest.mark.parametrize("size", SIZES)
def test_one_token_moves_every_entry_of_a_selective_state(size, kernel_sizes):
    mx.random.seed(size)
    rows, heads, groups, width = 3, 4, 2, 16
    x = mx.random.normal((rows, 1, heads, width))
    B, C = (mx.random.normal((rows, 1, groups, size)) for _ in range(2))
    dt = mx.random.normal((rows, 1, heads))
    state = mx.random.normal((rows, heads, width, size))
    A_log, D = mx.log(mx.arange(1, heads + 1, dtype=mx.float32)), mx.ones(heads)
    y, new = recurrent.ssm_update(x, A_log, B, C, D, dt, mx.zeros(heads), state)
    want_y, want = scan_in_float32(
        x, A_log, B, C, D, mx.logaddexp(dt, mx.array(0.0)), state
    )
    assert apart(new, want) < ROUNDING
    assert apart(y, want_y) < ROUNDING
    assert set(kernel_sizes) == expected_sizes(size)


@pytest.mark.parametrize("size", SIZES)
def test_every_entry_of_an_rwkv7_state_moves(size, kernel_sizes):
    args = Rwkv7Args(
        model_type="rwkv7",
        vocab_size=64,
        hidden_size=2 * size,
        intermediate_size=64,
        norm_eps=1e-5,
        head_dim=size,
        num_hidden_layers=1,
        a_low_rank_dim=8,
        v_low_rank_dim=8,
        gate_low_rank_dim=8,
        decay_low_rank_dim=8,
    )
    layer = rwkv7.Rwkv7TimeMixing(args, layer_idx=0)
    mx.random.seed(size)
    r, w, k, v, a, b = (mx.random.uniform(shape=(2, 3, 2, size)) for _ in range(6))
    a, b = a / size, b / size
    state = mx.random.normal((2, 2, size, size))
    y, new = layer._wkv7(r, w, k, v, a, b, state)
    want_y, want = wkv7_in_float32(r, w, k, v, a, b, state)
    assert apart(new, want) < ROUNDING
    assert apart(y, want_y) < ROUNDING
    assert set(kernel_sizes) == expected_sizes(size)

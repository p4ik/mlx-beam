"""The vendored mlx-lm: self-contained import, and the local changes listed in
VENDORED.md hold on tiny random-weight models and on the caches alone."""

import ast
import contextlib
import dataclasses
import gc
import importlib
import inspect
import pkgutil
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import pytest

import mlx_beam
from mlx_beam._vendor import mlx_lm as vendored
from mlx_beam._vendor.mlx_lm.generate import (
    BatchGenerator,
    GenerationBatch,
    PromptProcessingBatch,
)
from mlx_beam._vendor.mlx_lm.models import (
    gemma4,
    kimi_linear,
    lille_130m,
    qwen3_next,
    youtu_llm,
)
from mlx_beam._vendor.mlx_lm.models.cache import (
    ArraysCache,
    BatchRotatingKVCache,
    make_prompt_cache,
)
from mlx_beam.engine import Engine, InvalidRequest
from mlx_beam.engine.core import model_context_length, model_vocab_size
from mlx_beam.engine.request import GenerationRequest, SamplingParams

TINY_HYBRID = dict(
    model_type="qwen3_next",
    hidden_size=32,
    num_hidden_layers=4,
    intermediate_size=64,
    num_attention_heads=2,
    linear_num_value_heads=2,
    linear_num_key_heads=2,
    linear_key_head_dim=16,
    linear_value_head_dim=16,
    linear_conv_kernel_dim=4,
    num_experts=4,
    num_experts_per_tok=2,
    decoder_sparse_step=1,
    shared_expert_intermediate_size=32,
    mlp_only_layers=[],
    moe_intermediate_size=32,
    rms_norm_eps=1e-6,
    vocab_size=64,
    num_key_value_heads=1,
    rope_theta=10000.0,
    partial_rotary_factor=0.25,
    max_position_embeddings=512,
    head_dim=16,
    full_attention_interval=2,
)


def _model_classes():
    folder = importlib.import_module(vendored.__name__ + ".models")
    for module in pkgutil.iter_modules(folder.__path__, folder.__name__ + "."):
        module = importlib.import_module(module.name)
        if hasattr(module, "Model") and hasattr(module, "ModelArgs"):
            yield pytest.param(module, id=module.__name__.rpartition(".")[2])


@pytest.mark.parametrize("module", list(_model_classes()))
def test_the_engine_finds_the_vocabulary_size_of_every_model_class(module):
    """It checks the token ids of a request against it. The model is an empty
    shell: its args under the name the class keeps them, and one size in them."""
    kept = []
    for cls in module.Model.__mro__:
        init = vars(cls).get("__init__")
        if init is not None and cls.__module__.startswith(vendored.__name__):
            _, args, *_ = inspect.signature(init).parameters
            kept += re.findall(rf"self\.(\w+) = {args}\n", inspect.getsource(init))
    fields = {field.name for field in dataclasses.fields(module.ModelArgs)}
    sizes = object.__new__(module.ModelArgs)
    for name in fields & {"vocab_size", "num_vocab"}:
        setattr(sizes, name, 64)
    if "text_config" in fields:
        sizes.text_config = {"vocab_size": 64}
    assert kept
    assert model_vocab_size(SimpleNamespace(**{kept[0]: sizes})) == 64


def test_the_vocabulary_size_is_the_one_the_text_model_is_built_with():
    # The wrapper has a size of its own, which the text_config replaces.
    args = gemma4.ModelArgs(text_config={"vocab_size": 64})
    assert args.vocab_size != 64 and args.text.vocab_size == 64
    assert model_vocab_size(SimpleNamespace(args=args)) == 64


YOUTU = dict(
    vocab_size=64,
    hidden_size=32,
    intermediate_size=64,
    num_hidden_layers=1,
    num_attention_heads=2,
    num_key_value_heads=2,
    kv_lora_rank=16,
    q_lora_rank=16,
    qk_rope_head_dim=8,
    v_head_dim=8,
    qk_nope_head_dim=8,
    max_position_embeddings=128,
)


@pytest.mark.parametrize(
    "fields",
    [
        {"tokens": [1, 64]},
        {"tokens": [1], "sampling": SamplingParams(logit_bias={64: 1.0})},
        {"tokens": [1], "sampling": SamplingParams(temperature=1.0, top_k=64)},
    ],
    ids=["prompt", "logit_bias", "top_k"],
)
def test_a_class_that_calls_its_args_config_has_its_requests_checked(fields):
    # Checked alone: nothing is to run with such an id.
    engine = Engine(youtu_llm.Model(youtu_llm.ModelArgs(**YOUTU)))
    with pytest.raises(InvalidRequest, match="64"):
        engine._validate(GenerationRequest(**fields))
    assert engine.max_context == 128


@pytest.mark.parametrize(
    "module, name", [(kimi_linear, "model_max_length"), (lille_130m, "block_size")]
)
def test_a_context_length_under_another_name_is_found(module, name):
    sizes = object.__new__(module.ModelArgs)
    assert name in {field.name for field in dataclasses.fields(sizes)}
    setattr(sizes, name, 512)
    assert model_context_length(SimpleNamespace(args=sizes)) == 512


@pytest.mark.parametrize("bits", [None, 4])
def test_a_vocabulary_size_the_args_lack_is_that_of_the_embedding(bits):
    model = tiny_hybrid()
    model.args.vocab_size = None
    if bits:
        nn.quantize(model, group_size=32, bits=bits)
    assert model_vocab_size(model) == 64


def tiny_hybrid(seed=0):
    mx.random.seed(seed)
    model = qwen3_next.Model(qwen3_next.ModelArgs(**TINY_HYBRID))
    mx.eval(model.parameters())
    return model


def greedy_tokens(model, prompts, max_tokens, **kw):
    gen = BatchGenerator(model, max_tokens=max_tokens, stop_tokens=[], **kw)
    uids = gen.insert(prompts)
    out = {u: [] for u in uids}
    while any(len(t) < max_tokens for t in out.values()):
        _, generated = gen.next()
        for r in generated:
            out[r.uid].append(r.token)
    gen.close()
    return [out[u] for u in uids]


def test_import_is_self_contained():
    code = (
        "import sys; import mlx_beam._vendor.mlx_lm as v; "
        "from mlx_beam._vendor.mlx_lm.models import cache, qwen3_next, llama; "
        "assert 'mlx_lm' not in sys.modules, 'top-level mlx_lm imported'; "
        "print(v.UPSTREAM_COMMIT)"
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
    assert res.stdout.strip() == vendored.UPSTREAM_COMMIT


def top_level_imports(root: Path) -> list[str]:
    """Places under `root` that import the package by the name `mlx_lm`,
    statically or through `import_module` / `__import__`."""
    found = []
    for file in sorted(root.rglob("*.py")):
        for node in ast.walk(ast.parse(file.read_text())):
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0:
                names = [node.module or ""]
            elif (
                isinstance(node, ast.Call)
                and node.args
                and getattr(node.func, "attr", getattr(node.func, "id", None))
                in ("import_module", "__import__")
            ):
                arg = node.args[0]
                if isinstance(arg, ast.JoinedStr) and arg.values:
                    arg = arg.values[0]
                value = getattr(arg, "value", None)
                names = [value] if isinstance(value, str) else []
            else:
                continue
            if any(n.split(".")[0] == "mlx_lm" for n in names):
                found.append(f"{file.relative_to(root)}:{node.lineno}")
    return found


def test_no_vendored_file_imports_the_top_level_name():
    # Such an import loads an installed mlx-lm beside the vendored one, with
    # no error: two copies of every class, and module flags set on the wrong one.
    assert top_level_imports(Path(vendored.__file__).parent) == []


def load_time_imports(root: Path) -> dict[str, str]:
    """Top-level package names the files under `root` import when they load,
    each with one place. An import in a function, under `try` or under
    `TYPE_CHECKING` is not one: the file loads without it."""
    found = {}

    def walk(file, body):
        for node in body:
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module] if node.level == 0 else []
            elif isinstance(node, ast.If):
                if "TYPE_CHECKING" not in ast.unparse(node.test):
                    walk(file, node.body + node.orelse)
                continue
            elif isinstance(node, (ast.ClassDef, ast.With)):
                walk(file, node.body)
                continue
            else:
                continue
            for name in names:
                place = f"{file.relative_to(root)}:{node.lineno}"
                found.setdefault(name.split(".")[0], place)

    for file in sorted(root.rglob("*.py")):
        walk(file, ast.parse(file.read_text()).body)
    return found


def test_the_core_loads_on_what_it_declares(tmp_path):
    # An import the core does not declare fails on a clean install and passes
    # in a development environment, which has the package for another reason.
    import re
    import tomllib

    project = Path(__file__).resolve().parent.parent / "pyproject.toml"
    declared = {
        re.match(r"[\w.-]+", line).group().replace("-", "_")
        for line in tomllib.loads(project.read_text())["project"]["dependencies"]
    }
    own = declared | sys.stdlib_module_names | {"mlx_beam"}
    imports = load_time_imports(Path(mlx_beam.__file__).parent)
    assert {"mlx", "tiktoken", "transformers", "huggingface_hub"} <= set(imports)
    assert {n: place for n, place in imports.items() if n not in own} == {}
    (tmp_path / "x.py").write_text(
        "import os\n"
        "import PIL.Image\n"
        "try:\n    import modelscope\nexcept ImportError:\n    pass\n"
        "def late():\n    import torch\n"
        "class Holder:\n    from scipy import special\n"
    )
    late = load_time_imports(tmp_path)
    assert {n: place for n, place in late.items() if n not in own} == {
        "PIL": "x.py:2",
        "scipy": "x.py:10",
    }


def vendor_tool():
    """`tools/vendor_diff.py` as a module, and the mlx-lm part of its config."""
    import importlib.util
    import tomllib

    tools = Path(__file__).resolve().parent.parent / "tools"
    spec = importlib.util.spec_from_file_location(
        "vendor_diff", tools / "vendor_diff.py"
    )
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    part = tomllib.loads((tools / "vendor.toml").read_text())["parts"]["mlx-lm"]
    return tool, part


def test_the_package_names_the_commit_the_vendor_tool_compares_with():
    assert vendored.UPSTREAM_COMMIT == vendor_tool()[1]["commit"]


def vendor_config():
    import tomllib

    text = (
        Path(__file__).resolve().parent.parent / "tools" / "vendor.toml"
    ).read_text()
    return tomllib.loads(text)


def test_the_inventory_of_the_tree_has_no_gap():
    tool, config = vendor_tool()[0], vendor_config()
    assert tool.inventory(config["parts"], config["adapted"]) == []


def test_a_local_entry_without_a_file_is_a_gap():
    tool, config = vendor_tool()[0], vendor_config()
    config["parts"]["mlx-lm"]["local"].append("gone.py")
    gaps = tool.inventory(config["parts"], config["adapted"])
    assert gaps == ["mlx-lm: listed as local but not there: gone.py"]


def test_a_vendored_folder_without_a_part_or_a_mention_is_a_gap(monkeypatch):
    tool, config = vendor_tool()[0], vendor_config()
    gone = config["parts"].pop("mlx-lm")
    gaps = tool.inventory(config["parts"], config["adapted"])
    assert gaps == [f"{gone['dest']}: no part in tools/vendor.toml"]
    # A text that names none of the towers.
    other = tool.ROOT / "licenses" / "mlx-optiq.txt"
    monkeypatch.setattr(tool, "nearest_doc", lambda dest: other)
    gaps = tool.inventory(config["parts"], config["adapted"])
    said = "mlx-vlm-vision: qwen3_vl/ not mentioned in licenses/mlx-optiq.txt"
    assert said in gaps


def test_adapted_code_without_its_file_license_or_entry_is_a_gap(tmp_path, monkeypatch):
    tool, config = vendor_tool()[0], vendor_config()
    gone = {"files": ["mlx_beam/engine/gone.py"], "license": "licenses/gone.txt"}
    # Named in a text of VENDORED.md, but without a row in the table.
    unlisted = {"files": ["mlx_beam/engine/layout.py"], "license": "LICENSE"}
    adapted = {**config["adapted"], "gone": gone, "unlisted": unlisted}
    assert tool.inventory(config["parts"], adapted) == [
        "gone: no file mlx_beam/engine/gone.py",
        "gone: mlx_beam/engine/gone.py not listed in VENDORED.md",
        "gone: no license text licenses/gone.txt",
        "unlisted: mlx_beam/engine/layout.py not listed in VENDORED.md",
    ]
    empty = tmp_path / "empty.txt"
    empty.touch()
    config["adapted"]["mlx-optiq"]["license"] = str(empty)
    file = config["adapted"]["mlx-lm"]["files"].pop()
    assert tool.inventory(config["parts"], config["adapted"]) == [
        f"mlx-optiq: no license text {empty}",
        f"{file}: listed in VENDORED.md, but not in tools/vendor.toml",
    ]


def test_a_folder_with_ignored_files_only_is_no_part(tmp_path, monkeypatch):
    tool, config = vendor_tool()[0], vendor_config()
    left = tmp_path / "gone" / "__pycache__"
    left.mkdir(parents=True)
    (left / "x.pyc").touch()
    (tmp_path / "gone" / ".DS_Store").touch()
    monkeypatch.setattr(tool, "VENDOR_TREES", [tmp_path])
    assert tool.inventory(config["parts"], config["adapted"]) == []
    (tmp_path / "gone" / "x.py").touch()
    assert tool.folders(tmp_path) == [tmp_path / "gone"]


def test_the_commit_clock_counts_under_the_included_directories(tmp_path):
    # A new model is a new directory: no file of the pin is touched.
    tool, part = vendor_tool()
    paths = tool.clock_paths(part, {}, tmp_path)
    assert "mlx_lm/models" in paths and "mlx_lm/generate.py" in paths
    files = {Path("a.py"): tmp_path / "mlx_vlm" / "models" / "a.py"}
    assert tool.clock_paths({}, files, tmp_path) == ["mlx_vlm/models/a.py"]


def test_export_writes_upstream_as_the_tree_carries_it(tmp_path, monkeypatch):
    tool, part = vendor_tool()
    src = tmp_path / "upstream"
    (src / "models").mkdir(parents=True)
    (src / "models" / "x.py").write_text("from mlx_lm.models import cache\n")
    (src / "x.jinja").write_text("from mlx_lm.models import cache\n")
    files = {Path(rel): src / rel for rel in ("models/x.py", "x.jinja")}
    monkeypatch.setattr(tool, "fetch_upstream", lambda part, tmp: files)
    tool.export_part(part, tmp_path / "out")
    carried = (tmp_path / "out" / "models" / "x.py").read_text()
    assert carried == "from mlx_beam._vendor.mlx_lm.models import cache\n"
    assert (tmp_path / "out" / "x.jinja").read_text() == (src / "x.jinja").read_text()


def test_the_rewrite_rules_reach_every_import_the_tree_must_not_keep(tmp_path):
    tool, part = vendor_tool()
    upstream = (
        "from mlx_lm.models.cache import KVCache\n"
        "def load(name):\n"
        "    from mlx_lm.layers import attention\n"
        '    a = importlib.import_module(f"mlx_lm.models.{name}")\n'
        '    b = importlib.import_module("mlx_lm.tuner")\n'
        '    c = importlib.import_module(\n        f"mlx_lm.models.{name}"\n    )\n'
        '    return "from mlx_lm import load, generate"\n'
    )
    carried = tool.rewritten(part, "models/x.py", upstream.encode()).decode()
    (tmp_path / "x.py").write_text(carried)
    assert top_level_imports(tmp_path) == []
    assert carried.count("mlx_beam._vendor.mlx_lm.") == 5
    # A model card's sample code names the package its reader installs.
    assert '"from mlx_lm import load, generate"' in carried
    template = tool.rewritten(part, "chat_templates/x.jinja", upstream.encode())
    assert template == upstream.encode()
    # What the rules do not reach, the guard above reports.
    (tmp_path / "x.py").write_text("import mlx_lm\nfrom mlx_lm import utils\n")
    assert top_level_imports(tmp_path) == ["x.py:1", "x.py:2"]


def test_the_exact_switch_sits_on_the_module_every_model_s_attention_is_from():
    # Another copy of the function would not read the switch, and nothing would say
    # so.
    from mlx_beam._vendor.mlx_lm.layers import attention
    from mlx_beam.engine.exact import exact_forward
    from mlx_beam.mlx_kernels.fused import AS_SINGLE_TOKENS

    name = "scaled_dot_product_attention"
    root = Path(vendored.__file__).parent
    strays = []
    for file in sorted(root.rglob("*.py")):
        for node in ast.walk(ast.parse(file.read_text())):
            if isinstance(node, ast.FunctionDef) and node.name == name:
                stray = file != Path(attention.__file__)
            elif isinstance(node, ast.ImportFrom):
                stray = any(a.name == name for a in node.names) and (
                    node.level > 0 or node.module != attention.__name__
                )
            else:
                continue
            if stray:
                strays.append(f"{file.relative_to(root)}:{node.lineno}")
    assert strays == []
    assert getattr(attention, name).__globals__["AS_SINGLE_TOKENS"] is AS_SINGLE_TOKENS
    assert AS_SINGLE_TOKENS.get() is False
    with exact_forward():
        assert AS_SINGLE_TOKENS.get() is True
    assert AS_SINGLE_TOKENS.get() is False


def test_a_batch_of_new_arrays_caches_masks_nothing():
    """No row has padding, so the recurrent layers of a new prompt run without a mask,
    in their fast kernels. The batch knows its rows without any array."""
    merged = ArraysCache.merge([ArraysCache(1), ArraysCache(1)])
    assert merged.batch_size == 2 and merged.make_mask(5) is None
    merged.extend(ArraysCache.merge([ArraysCache(1)]))
    assert merged.batch_size == 3 and merged.make_mask(5) is None
    merged.filter(mx.array([0, 2]))
    assert merged.batch_size == 2 and merged.make_mask(5) is None
    other = ArraysCache(1)
    other[0] = mx.ones((1, 4))
    merged.extend(other)
    assert merged[0].tolist() == [[0] * 4, [0] * 4, [1] * 4]
    assert merged.batch_size == 3 and merged.make_mask(5) is None


def test_a_row_with_padding_brings_the_mask_back():
    """It joins rows that have none, and may leave them again."""

    def filled(left_padding=None):
        cache = ArraysCache(1, left_padding=left_padding)
        cache[0] = mx.zeros((1, 4))
        return cache

    batch = ArraysCache.merge([ArraysCache(1)])
    batch[0] = mx.zeros((1, 4))
    batch.advance(3)
    assert batch.make_mask(4) is None
    batch.extend(filled(left_padding=[2]))
    assert batch.make_mask(4).tolist() == [[True] * 4, [False, False, True, True]]
    batch.filter([0])
    mask = batch.make_mask(4)
    assert mask is None or mask.all()


def test_arrays_cache_masks_a_right_padded_prefill_by_its_lengths():
    merged = ArraysCache.merge([ArraysCache(1), ArraysCache(1)])
    merged.prepare(lengths=[3, 5])
    mask = merged.make_mask(5)
    assert mask.tolist() == [
        [True, True, True, False, False],
        [True, True, True, True, True],
    ]
    merged.finalize()
    assert merged.make_mask(5) is None


@pytest.fixture
def masks(monkeypatch) -> list:
    """The masks of the recurrent layers, call by call."""
    seen = []
    make_mask = ArraysCache.make_mask

    def watched(self, tokens):
        mask = make_mask(self, tokens)
        seen.append(None if mask is None else mask.tolist())
        return mask

    monkeypatch.setattr(ArraysCache, "make_mask", watched)
    return seen


FEW, MANY = [3, 7, 11], [5, 9, 13, 17, 21, 25, 29, 33, 37, 41]


def test_a_padded_call_after_one_without_a_mask_leaves_each_row_its_own(masks):
    """Two new prompts read three tokens together, then two and seven: the shorter row
    is padded for that call alone."""
    model, prompts = tiny_hybrid(), [[1, 2, *FEW], MANY]

    def read(rows, *calls):
        caches = [make_prompt_cache(model) for _ in rows]
        batch = PromptProcessingBatch(model, list(range(len(rows))), caches)
        for a, b in calls:
            batch.prompt([row[a:b] for row in rows])
        return [batch.extract_cache(i) for i in range(len(rows))]

    together = read(prompts, (0, 3), (3, 10))
    # One mask serves all recurrent layers of a call.
    assert masks == [None, [[True] * 2 + [False] * 5, [True] * 7]]
    for prompt, cache in zip(prompts, together, strict=True):
        [alone] = read([prompt], (0, 3), (3, 10))
        for got, want in zip(cache, alone, strict=True):
            if isinstance(got, ArraysCache):
                for g, w in zip(got.cache, want.cache, strict=True):
                    assert mx.allclose(g, w, atol=1e-5, rtol=1e-4)
        token = mx.array([[prompt[-1]]])
        got, want = (model(token, cache=c)[0, -1] for c in (cache, alone))
        assert mx.allclose(got, want, atol=1e-4, rtol=1e-3)


@pytest.mark.parametrize("after", [0, 1, 4])
@pytest.mark.parametrize("is_cached", [False, True], ids=["new", "cached"])
def test_rows_that_join_and_leave_give_the_tokens_they_give_alone(
    after, is_cached, masks
):
    """The second prompt has another length, comes after so many tokens of the first,
    from the prompt cache or not, and goes on when the first has ended."""
    model = tiny_hybrid()
    first, second = (
        greedy_tokens(model, [MANY], 6)[0],
        greedy_tokens(model, [FEW], 12)[0],
    )
    cache, rest = make_prompt_cache(model), FEW
    if is_cached:
        mx.eval(model(mx.array([FEW[:2]]), cache=cache))
        rest = FEW[2:]
    gen, found = BatchGenerator(model, stop_tokens=[]), {}

    def run(uid, tokens):
        while len(found.get(uid, [])) < tokens:
            for r in gen.next()[1]:
                found.setdefault(r.uid, []).append(r.token)

    [one] = gen.insert([MANY], max_tokens=[6])
    run(one, after)
    [two] = gen.insert([rest], max_tokens=[12], caches=[cache])
    # Either can end first: how much of a prompt is read beside an answer is a matter
    # of time.
    run(two, 12)
    run(one, 6)
    gen.close()
    assert (found[one], found[two]) == (first, second)
    assert set(map(str, masks)) == {"None"}


def test_batch_matches_solo_on_hybrid():
    # Two prompts of different length share a prefill batch; each must decode
    # exactly as it does alone. The scheduler never pads (width = shortest
    # segment) and the hand-over of the short one must not disturb the other.
    model = tiny_hybrid()
    short = [3, 7, 11]
    long = [5, 9, 13, 17, 21, 25, 29, 33, 37, 41]
    solo_short = greedy_tokens(model, [short], 8)[0]
    solo_long = greedy_tokens(model, [long], 8)[0]
    batched = greedy_tokens(model, [short, long], 8, prefill_batch_size=2)
    assert batched[0] == solo_short
    assert batched[1] == solo_long


def test_prefill_slice_keeps_output():
    # Chunk boundaries change only the reduction order, not the tokens.
    model = tiny_hybrid()
    prompt = list(range(1, 40))
    wide = greedy_tokens(model, [prompt], 6, prefill_step_size=64, prefill_slice=64)
    narrow = greedy_tokens(model, [prompt], 6, prefill_step_size=64, prefill_slice=5)
    assert wide == narrow


def test_scheduler_alternates_under_sharing():
    # A decoding sequence keeps receiving tokens while a long prompt prefills.
    model = tiny_hybrid()
    gen = BatchGenerator(
        model, max_tokens=6, stop_tokens=[], prefill_slice=4, prefill_batch_size=1
    )
    (first,) = gen.insert([[3, 7, 11]])
    seen_first = 0
    while seen_first < 2:
        seen_first += sum(r.uid == first for r in gen.next()[1])
    (second,) = gen.insert([list(range(1, 30))])
    calls = 0
    first_tokens_during_prefill = 0
    while True:
        _, generated = gen.next()
        calls += 1
        first_tokens_during_prefill += sum(r.uid == first for r in generated)
        if any(r.uid == second for r in generated):
            break
        assert calls < 50
    gen.close()
    assert first_tokens_during_prefill >= 1


def test_decode_burst_ends_when_a_row_finishes():
    """While a prefill shares the worker, decode runs for a time budget; a
    row that finishes inside that burst ends it, so its extracted cache is
    evaluated before the next step instead of forcing batch-wide copies."""
    model = tiny_hybrid()
    gen = BatchGenerator(
        model, max_tokens=40, stop_tokens=[], prefill_slice=4, prefill_batch_size=2
    )
    short, long_ = gen.insert([[3, 7, 11], [5, 9, 13]], max_tokens=[3, 40])
    seen = {short: 0, long_: 0}
    while min(seen.values()) < 1:
        for r in gen.next()[1]:
            seen[r.uid] += 1
    # A prefill now shares the worker; give every burst a budget of seconds.
    gen.insert([list(range(1, 30))])
    for _ in range(20):
        gen._last_prefill_s = 10.0
        _, generated = gen.next()
        if any(r.uid == short and r.finish_reason is not None for r in generated):
            break
    else:
        raise AssertionError("the short row never finished")
    gen.close()
    # Both rows step together; the burst stopped at the step that finished
    # the short row, so the long one got no more tokens in this call.
    assert sum(r.uid == long_ for r in generated) == sum(
        r.uid == short for r in generated
    )


READY = [3]
SHORT = [3, 5, 7, 9, 11, 13, 15, 17]
# Ids stay inside the 64-row table: a lookup past it reads foreign memory.
LONG = [1 + i % 60 for i in range(600)]


def scheduler(concurrency, **kw):
    """The generator of the starvation tests, with one decode step per
    decode turn: a share makes a burst last part of the last prefill call's
    wall time, and which call does what would depend on the machine."""
    return BatchGenerator(
        tiny_hybrid(),
        max_tokens=2,
        stop_tokens=[],
        prefill_slice=64,
        prefill_batch_size=concurrency,
        decode_share=0,
        **kw,
    )


def test_a_generator_that_was_refused_ends_without_an_error(monkeypatch):
    """The refusal of its batch is all that is raised: nothing was wired yet,
    so there is nothing to give back."""

    class Refused(GenerationBatch):
        @classmethod
        def empty(cls, model, fallback_sampler):
            raise RuntimeError("this model is not covered")

    ignored = []
    monkeypatch.setattr(sys, "unraisablehook", ignored.append)
    with pytest.raises(RuntimeError, match="not covered"):
        BatchGenerator(None, generation_batch=Refused)
    gc.collect()
    assert not [str(i.exc_value) for i in ignored]


@pytest.mark.parametrize(
    "decode, prompt", [(1, 1), (1, 2), (2, 2), (4, 2), (4, 4), (8, 8)]
)
def test_no_more_rows_than_the_decode_concurrency(decode, prompt):
    """Rows end at different steps, and prompts are read beside those that go
    on: each has a row to decode in, none is handed to a batch that is full."""
    gen = BatchGenerator(
        tiny_hybrid(),
        stop_tokens=[],
        completion_batch_size=decode,
        prefill_batch_size=prompt,
    )
    left = set(gen.insert([SHORT] * 20, max_tokens=[2 + i % 5 for i in range(20)]))
    most = 0
    while left:
        _, generated = gen.next()
        left -= {r.uid for r in generated if r.finish_reason}
        most = max(most, len(gen._generation_batch) + len(gen._prompt_batch))
    gen.close()
    assert most == decode


@pytest.mark.parametrize("decode, prompt", [(1, 1), (2, 2), (8, 2)])
def test_a_full_batch_decodes_on_beside_prompts_that_wait(decode, prompt):
    """`next_generated` gives tokens until every row is done: `batch_generate`
    takes an empty answer for the end."""
    gen = BatchGenerator(
        tiny_hybrid(),
        stop_tokens=[],
        completion_batch_size=decode,
        prefill_batch_size=prompt,
    )
    left = dict.fromkeys(gen.insert([SHORT] * 20, max_tokens=[5] * 20), 5)
    while generated := gen.next_generated():
        for r in generated:
            left[r.uid] -= 1
    gen.close()
    assert not any(left.values())


def beside_newcomers(gen, long_, kinds, calls):
    """Row `long_` prefills beside newcomers of `kinds`, one queued in turn
    whenever the queue is empty, until its first token; the newcomers left
    are then served. A wait counts the prefill calls (the calls that return
    prompt progress) from a newcomer's insertion to its first token: under
    `waits` while the long row prefills, under `tail` after it."""
    run = dict(first=None, waits={}, tail={}, guarded=[], after_relief=[], gap=0)
    sent, done, prefills, gap, inserted = {}, 0, 0, 0, 0
    relieved, prefilling = False, True
    for call in range(1, calls + 1):
        if run["first"] is None and not gen._unprocessed_sequences:
            kind = kinds[inserted % len(kinds)]
            inserted += 1
            (uid,) = gen.insert([list(kind)])
            sent[uid] = (prefills, "ready" if len(kind) == 1 else "short")
        queued = len(gen._unprocessed_sequences)
        room = min(gen.prefill_batch_size - len(gen._prompt_batch), queued)
        starved = gen.starved_calls
        prompt, generated = gen.next()
        if prompt:
            prefills += 1
            if relieved and room:
                run["after_relief"].append(queued - len(gen._unprocessed_sequences))
            step = [r.progress[0] - done for r in prompt if r.uid == long_]
            relieved = gen.starved_calls > starved
            if relieved:
                run["guarded"].append(step[0] if step else 0)
            if prefilling:
                gap = 0 if step else gap + 1
                run["gap"] = max(run["gap"], gap)
                done += step[0] if step else 0
                prefilling = not any(r.uid == long_ and r.end_of_prompt for r in prompt)
        for r in generated:
            if r.uid in sent:
                at, key = sent.pop(r.uid)
                run["waits" if prefilling else "tail"].setdefault(key, []).append(
                    prefills - at
                )
            if r.uid == long_ and run["first"] is None:
                run["first"] = call
        if run["first"] is not None and not sent:
            break
    run["unanswered"] = len(sent)
    return run


@pytest.mark.parametrize("concurrency", [2, 3, 4, 8])
def test_a_trickle_of_short_prompts_cannot_starve_a_long_prefill(concurrency):
    """Width is the shortest row's segment, so one short newcomer per call
    would hold a long prompt at a few tokens per call for as long as the
    trickle lasts. After two such calls the next one admits nobody, and the
    long row gets a whole slice; the call after it admits again, and a
    newcomer waits at most one prefill call more than without the guard."""
    gen = scheduler(concurrency)
    (long_,) = gen.insert([list(LONG)])
    run = beside_newcomers(gen, long_, [SHORT], calls=400)
    gen.close()
    # Its first token at call 94, at call 308 without the guard (2026-12-06,
    # M4 Pro, mlx 0.32.5).
    assert run["first"] is not None, "the long prompt is starving"
    assert run["first"] < 150 and gen.starved_calls >= 3
    assert run["unanswered"] == 0 and run["gap"] <= 1
    # Without the guard 3, and 5 beside the long row's last, narrow slice.
    assert max(run["waits"]["short"]) <= 4, run["waits"]
    assert max(run["tail"]["short"]) <= 5, run["tail"]
    # A counted call ran the long row's whole slice, and the next one admitted.
    assert run["guarded"] and all(s == 64 for s in run["guarded"]), run["guarded"]
    assert run["after_relief"] and all(run["after_relief"]), run["after_relief"]


@pytest.mark.parametrize("concurrency", [2, 3, 4, 8])
def test_rows_ready_on_arrival_cannot_starve_a_prefill(concurrency):
    """A row with one token left goes to decoding, and the call returns
    before the prefill round. One such newcomer per call must not keep a
    row that still needs its prefill waiting for as long as they arrive:
    the guarded call runs it, the call after it admits again, and a
    newcomer waits at most one prefill call more than without the guard."""
    gen = scheduler(concurrency)
    # Four slices; queued before the first call, which runs its first slice.
    (waiting,) = gen.insert([LONG[:200]])
    run = beside_newcomers(gen, waiting, [READY], calls=120)
    gen.close()
    # Its first token at call 21, none in 400 calls without the guard
    # (2026-12-06, M4 Pro, mlx 0.32.5).
    assert run["first"] is not None, "the prompt is starving"
    assert gen.starved_calls >= 2 and run["unanswered"] == 0 and run["gap"] <= 2
    # One prefill call without the guard.
    waits = run["waits"]["ready"] + run["tail"].get("ready", [])
    assert max(waits) <= 2, run
    assert run["guarded"] and all(run["guarded"]), run["guarded"]
    assert run["after_relief"] and all(run["after_relief"]), run["after_relief"]


@pytest.mark.parametrize("concurrency", [3, 4, 8])
@pytest.mark.parametrize(
    "kinds, ready, short",
    [([SHORT, SHORT, READY], 2, 7), ([READY, SHORT], 3, 4)],
    ids=["SSR", "RS"],
)
def test_mixed_newcomers_keep_the_long_prompt_going_at_a_bounded_cost(
    kinds, ready, short, concurrency
):
    """Short and ready newcomers in turn, at prompt concurrency 3 and more:
    a ready row's handover counts while a short newcomer still waits for
    its round, so a guarded call can run at the short row's width, and the
    call after it can hand that row over and run nothing. The long row
    still gets a call in every third prefill call; a ready newcomer waits
    up to two prefill calls more than without the guard."""
    gen = scheduler(concurrency)
    (long_,) = gen.insert([list(LONG)])
    run = beside_newcomers(gen, long_, kinds, calls=800)
    gen.close()
    assert run["first"] is not None, "the long prompt is starving"
    assert run["unanswered"] == 0 and run["gap"] <= 2
    waits = {k: v + run["tail"].get(k, []) for k, v in run["waits"].items()}
    # Without the guard a ready newcomer waits 1 prefill call, a short one
    # up to 7 (SSR) and 4 (RS) as here (2026-12-06, M4 Pro, mlx 0.32.5).
    assert max(waits["ready"]) <= ready, run
    assert max(waits["short"]) <= short, run


def until_handed(gen, uid):
    """Calls next() until row `uid` goes to decoding; returns that call's
    prompt responses."""
    for _ in range(20):
        prompt, _ = gen.next()
        if any(r.uid == uid and r.end_of_prompt for r in prompt):
            return prompt
    raise AssertionError("the row never went to decoding")


def ready_rows_before_its_call(gen, uid):
    """Ready rows handed over before row `uid` gets its next prefill call."""
    handed = 0
    for _ in range(60):
        if not gen._unprocessed_sequences:
            gen.insert([list(READY)])
        prompt, _ = gen.next()
        if any(r.uid == uid for r in prompt):
            return handed
        handed += len(prompt)
    raise AssertionError("the prompt is starving")


def beside_ready_rows(gen, uid, n):
    """Hands `n` ready rows over beside row `uid`; the queue is empty after."""
    for _ in range(n):
        (ready,) = gen.insert([list(READY)])
        until_handed(gen, ready)


def test_a_cancelled_prefill_takes_its_starvation_count_along():
    """The guard counts the calls that the rows waiting now went without. A
    cancelled row takes that count along, also while newcomers queue: a
    prompt queued right after it waits as long before its call as on a
    fresh generator, where the ready row admitted with it does not count."""
    gen = scheduler(2)
    (first,) = gen.insert([LONG[:200]])
    gen.next()
    beside_ready_rows(gen, first, 2)
    gen.remove([first])
    (later, _) = gen.insert([LONG[:200], list(READY)])
    reused = ready_rows_before_its_call(gen, later)
    gen.close()

    gen = scheduler(2)
    (later, _) = gen.insert([LONG[:200], list(READY)])
    # The ready row admitted with it, then the two that arm the guard.
    assert reused == ready_rows_before_its_call(gen, later) == 3
    gen.close()


def test_a_cancelled_prefill_does_not_pass_its_count_to_a_newer_one():
    """A second long prompt admitted beside the first while ready rows go
    over has not waited through those calls. Cancelling the first ends the
    count: the second waits as long before its call as a prompt that
    prefilled alone."""
    gen = scheduler(3)
    (first,) = gen.insert([LONG[:200]])
    gen.next()
    beside_ready_rows(gen, first, 1)
    (second, ready) = gen.insert([LONG[:200], list(READY)])
    until_handed(gen, ready)
    gen.remove([first])
    reused = ready_rows_before_its_call(gen, second)
    gen.close()

    gen = scheduler(3)
    (alone,) = gen.insert([LONG[:200]])
    gen.next()
    assert reused == ready_rows_before_its_call(gen, alone) == 2
    gen.close()


def test_an_old_row_handed_over_beside_a_newcomer_does_not_count():
    """A short row's own prefill ends in the call that admits a ready
    newcomer, and both go over: the call returns before the round with or
    without the newcomer, so it does not count. Only the narrow call before
    it counted, and one more ready row goes over before the long row's call."""
    gen = scheduler(3)
    (long_,) = gen.insert([LONG[:200]])
    gen.next()
    (short,) = gen.insert([list(SHORT)])
    gen.next()
    (ready,) = gen.insert([list(READY)])
    prompt = until_handed(gen, ready)
    assert {r.uid for r in prompt} == {short, ready}
    assert ready_rows_before_its_call(gen, long_) == 1
    gen.close()


class Gate:
    """A prefill valve that holds every round back while closed."""

    closed = False

    def width(self, wanted):
        return None if self.closed else wanted

    def peek(self, wanted, beside=0):
        return None if self.closed else wanted

    def fits(self, tokens):
        return not self.closed

    def takes(self, tokens):
        return tokens

    def make_room(self, sizes):
        return len(sizes)

    def begin(self, tokens):
        pass

    def observe(self, tokens):
        pass

    def round(self):
        return contextlib.nullcontext()


def until_called(gen, uid):
    """Calls next(), a ready row queued whenever the queue is empty, until
    row `uid` gets a prefill call; returns that call's prompt responses."""
    for _ in range(20):
        if not gen._unprocessed_sequences:
            gen.insert([list(READY)])
        prompt, _ = gen.next()
        if any(r.uid == uid for r in prompt):
            return prompt
    raise AssertionError("the row never got its call")


def test_the_decoding_rows_hear_whether_the_step_before_is_over():
    """A prefill call waited for it. A round that the valve holds back waited
    for nothing, and the first step of a prompt was only just sent off."""
    gate, heard = Gate(), []
    gen = scheduler(2, prefill_valve=gate)
    gen.insert([list(SHORT)], max_tokens=[50])
    while not len(gen._generation_batch):
        gen.next()
    gen._generation_batch.paused = lambda is_idle=True: heard.append(is_idle)
    gen.insert([LONG[:200]], max_tokens=[2])
    gen.next(), gen.next()  # the tokens go out before the prefill call
    assert heard == [True]
    gate.closed = True
    gen.next(), gen.next()
    assert heard == [True, False]
    gate.closed = False
    while gen._currently_processing:
        gen.next()
    gen.close()
    assert heard[-1] is False and heard.count(False) == 2


def test_a_guarded_call_the_valve_holds_back_is_not_counted():
    """starved_calls counts the guarded calls that ran. While the valve
    holds every round back, the guard stays armed and nothing is counted;
    the first round it lets through runs the waiting row alone, once."""
    gate = Gate()
    gen = scheduler(2, prefill_valve=gate)
    (long_,) = gen.insert([LONG[:200]])
    gen.next()
    beside_ready_rows(gen, long_, 2)
    gate.closed = True
    for _ in range(6):
        if not gen._unprocessed_sequences:
            gen.insert([list(READY)])
        prompt, _ = gen.next()
        assert not any(r.uid == long_ for r in prompt)
    assert gen.stalled_calls >= 2 and gen.starved_calls == 0
    gate.closed = False
    prompt = until_called(gen, long_)
    assert [r.uid for r in prompt] == [long_] and gen.starved_calls == 1
    gen.close()


class Blockless(PromptProcessingBatch):
    """A prompt batch without image blocks; its rows can park all the same."""

    def block_widths(self, width, coming=()):
        return width, width, {}


def test_a_parked_row_keeps_its_starvation_count():
    """A row that went without its call twice and then waits in the lot
    for room keeps its count: brought back, its call is the guard's and is
    counted, as it would be had it not waited."""
    gate = Gate()
    gen = scheduler(2, prefill_valve=gate, prompt_batch=Blockless)
    (long_,) = gen.insert([LONG[:200]])
    gen.next()
    beside_ready_rows(gen, long_, 2)
    # As a round parks a row whose block does not fit beside the others.
    gen._park([0])
    gate.closed = True
    stalled = gen.stalled_calls
    while gen.stalled_calls == stalled:
        gen.next()
    gate.closed = False
    prompt = until_called(gen, long_)
    assert [r.uid for r in prompt] == [long_] and gen.starved_calls == 1
    gen.close()


def test_an_emptied_batch_keeps_no_current_tokens():
    """filter([]) leaves the batch empty; extend() must then start from the
    incoming batch's current tokens instead of concatenating onto the
    stale ones (a verify cycle takes the next tokens and never replaces
    the current ones, so an emptied batch would hold them for good)."""
    import mlx.core as mx

    from mlx_beam._vendor.mlx_lm.generate import GenerationBatch, StopSequences

    def batch(uids, tokens):
        # A model whose step samples a constant: the constructor runs one.
        def model(inputs, cache=None):
            return mx.zeros((inputs.shape[0], 1, 4))

        return GenerationBatch(
            model=model,
            uids=list(uids),
            inputs=mx.array(tokens),
            prompt_cache=[],
            tokens=[[] for _ in uids],
            samplers=[None] * len(uids),
            fallback_sampler=lambda lp: mx.argmax(lp, axis=-1),
            logits_processors=[[] for _ in uids],
            stop_sequences=[StopSequences([]) for _ in uids],
            max_tokens=[4] * len(uids),
        )

    a = batch([1, 2], [11, 12])
    assert a._current_tokens.tolist() == [11, 12]
    a.filter([])
    assert a._current_tokens is None and a._current_logprobs == []
    a.extend(batch([3], [13]))
    assert a.uids == [3] and a._current_tokens.tolist() == [13]


WINDOW = 8


def _window_keys(rows, positions):
    # A key names its row and position, so the mask can be read off the
    # keys it lets through; a right-padding token is -1, an unwritten column 0.
    vals = [
        [1000.0 * r + p + 1 if p is not None else -1.0 for p in ps]
        for r, ps in zip(rows, positions, strict=True)
    ]
    keys = mx.array(vals, dtype=mx.float32)[:, None, :, None]
    return keys, keys


def _feed(cache, rows, n, positions=None):
    at = cache.offset.tolist()
    if positions is None:
        positions = [[at[i] + j for j in range(n)] for i in range(len(rows))]
    return cache.update_and_fetch(*_window_keys(rows, positions))


@pytest.mark.parametrize(
    "source, ones, alone, before",
    [
        ("extend", 0, False, ([-3, 14], False, 17)),
        ("extend", 1, False, ([-13, 4], True, 1)),
        ("extend", 3, True, ([2], True, 3)),
        ("right_padding", 0, False, ([0, 19], False, 21)),
        ("right_padding", 1, False, ([-14, 5], True, 1)),
    ],
)
def test_rotating_mask_trims_what_the_update_trims(source, ones, alone, before):
    """A call of several tokens puts a rotated ring in temporal order and
    trims it; the mask is made before that and must trim the same. After
    `ones` one-token calls on a full window a row with left padding - it
    joined through `extend`, or it was right-padded - must still see its
    oldest key in the window. `alone` is the state of a verify of one row
    after decode steps; `before` is (left_padding, rotated, _idx) going in."""
    if source == "extend":
        cache = BatchRotatingKVCache(WINDOW, [0])
        _feed(cache, [0], 10)
        _feed(cache, [0], 10)
        other = BatchRotatingKVCache(WINDOW, [0])
        _feed(other, [1], 3)
        cache.extend(other)
    else:
        cache = BatchRotatingKVCache(WINDOW, [0, 0])
        _feed(cache, [0, 1], 1)
        cache.prepare(lengths=[20, 1], right_padding=[0, 19])
        _feed(cache, [0, 1], 20, [[1 + j for j in range(20)], [1] + [None] * 19])
        cache.finalize()
    rows = [0, 1]
    for _ in range(ones):
        _feed(cache, rows, 1)
    if alone:
        cache.filter([1])
        rows = [1]
    assert (cache.left_padding.tolist(), cache.rotated, cache._idx) == before

    at = cache.offset.tolist()
    mask = cache.make_mask(3, window_size=WINDOW)
    keys, _ = _feed(cache, rows, 3)
    L = keys.shape[2]
    assert mask.shape[-1] == L
    mask = mx.broadcast_to(mask, (len(rows), 1, 3, L))
    for r, row in enumerate(rows):
        line = keys[r, 0, :, 0].tolist()
        for q in range(3):
            p = at[r] + q
            seen = [k for k, m in zip(line, mask[r, 0, q].tolist(), strict=True) if m]
            want = [1000.0 * row + x + 1 for x in range(max(0, p - WINDOW + 1), p + 1)]
            assert seen == want, (row, p, seen, want)


@pytest.mark.parametrize("tail", [2, 3])
@pytest.mark.parametrize("name", ["gemma4_text", "gpt_oss", "muse_glimmer"])
def test_a_joined_row_matches_its_solo_run_after_a_one_token_call(name, tail):
    """A row that joins a longer batch sits behind left padding in the
    sliding layers. With `tail` 2 the other row's last segments make the
    joined row's first call one token wide on a full window, and its next
    call must still see the row's first token: its caches and the logprobs
    of its first decode step are those of a run alone. `tail` 3 has no
    one-token call and is the control."""
    from mlx_beam._vendor.mlx_lm.models import gemma4_text
    from tests.test_engine import GEMMA4_SHARED, _tiny
    from tests.test_model_classes import tiny

    if name == "gemma4_text":
        model = _tiny(gemma4_text, **GEMMA4_SHARED)
    else:
        model = tiny(name)
    a = [(3 * i + 5) % 64 for i in range(10 + tail)]
    b = [(7 * i + 11) % 64 for i in range(6)]

    def generator():
        return BatchGenerator(
            model,
            max_tokens=8,
            stop_tokens=[],
            prefill_batch_size=2,
            prefill_step_size=64,
            prefill_slice=64,
        )

    def caches_of(gen, uid):
        i = gen._prompt_batch.uids.index(uid)
        caches = [c.extract(i) for c in gen._prompt_batch.prompt_cache]
        mx.eval([(c.keys, c.values) for c in caches])
        return caches

    def first_logprobs(gen, uid):
        calls = 0
        while True:
            _, generated = gen.next()
            calls += 1
            assert calls < 50
            for r in generated:
                if r.uid == uid:
                    return r.logprobs

    gen = generator()
    (ua,) = gen.insert_segments([[a[:10], a[10:]]], max_tokens=[8])
    prompts, _ = gen.next()
    assert [(r.uid, r.progress) for r in prompts] == [(ua, (10, 10 + tail))]
    window = gen._prompt_batch.prompt_cache[0]
    assert isinstance(window, BatchRotatingKVCache)
    (ub,) = gen.insert([b], max_tokens=[2])
    progress = []
    calls = 0
    while not progress or progress[-1] != (5, 6):
        prompts, _ = gen.next()
        calls += 1
        assert calls < 50
        mine = [r.progress for r in prompts if r.uid == ub]
        if mine and not progress:
            # After the joined row's first call: the ring has wrapped with
            # `tail` 2, and the row sits behind the other's ten tokens.
            i = gen._prompt_batch.uids.index(ub)
            assert window.rotated is (tail == 2)
            assert tail == 3 or window._idx == 1
            # In the window are its own first tokens, and padding before them.
            own = window.keys.shape[2] - window.left_padding.tolist()[i]
            assert own == mine[0][0] == tail - 1
        progress += mine
    assert progress == ([(1, 6), (5, 6)] if tail == 2 else [(2, 6), (5, 6)])
    batched = caches_of(gen, ub)
    batched_logprobs = first_logprobs(gen, ub)
    gen.close()

    solo = generator()
    (us,) = solo.insert([b], max_tokens=[2])
    prompts, _ = solo.next()
    assert [(r.uid, r.progress) for r in prompts] == [(us, (5, 6))]
    alone = caches_of(solo, us)
    alone_logprobs = first_logprobs(solo, us)
    solo.close()

    assert len(batched) == len(alone)
    for got, want in zip(batched, alone, strict=True):
        for what, x, y in (
            ("keys", got.keys, want.keys),
            ("values", got.values, want.values),
        ):
            assert (x.shape, x.dtype) == (y.shape, y.dtype), what
            assert mx.allclose(x, y, atol=1e-4), (what, mx.abs(x - y).max().item())
    x, y = batched_logprobs, alone_logprobs
    assert (x.shape, x.dtype) == (y.shape, y.dtype)
    assert mx.allclose(x, y, atol=1e-4), mx.abs(x - y).max().item()

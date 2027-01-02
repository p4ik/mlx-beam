"""One flag says whether and how the KV cache is quantized, `--kv-bits`: what the
operator sets, else what the package names, else what is released for the model
family, else nothing. /health and the log name the bits in use and who chose them."""

import builtins
import io
import json
import os

import mlx.core as mx
import pytest
from mlx.utils import tree_flatten

from mlx_beam import cli, families, server
from mlx_beam._vendor.mlx_lm import utils
from mlx_beam._vendor.mlx_lm.models import gemma4, llama
from mlx_beam._vendor.mlx_lm.models.cache import KVCache
from mlx_beam.engine import Engine, EngineDead, KVPolicy, persist
from mlx_beam.package import sha256_of
from tests.stub_tokenizer import StubTokenizer
from tests.test_engine import GEMMA4_MEROMERO
from tests.test_model_classes import CLASSES
from tests.test_model_classes import tiny as tiny_class
from tests.test_quantized_kv import TINY_LLAMA, tiny_llama
from tests.test_start_checks import free_port

# What a checkpoint ships: 4 bits for the second of its two layers.
SHIPPED = [{"layer_idx": 1, "bits": 4, "group_size": 32}]
SHIPS = "extras/kv_config.json"
FOUR = {"bits": None, "group_size": 32, "layers": {1: 4}}
NONE = {"bits": None, "group_size": 64, "layers": {}}


def checkpoint(folder, *places, manifest=None, profile=SHIPPED):
    """A checkpoint with its profile in these places, and a package with a
    `manifest`: its entry for the profile, or None for one that ships none."""
    for place in places:
        (folder / place).parent.mkdir(parents=True, exist_ok=True)
        (folder / place).write_text(json.dumps(profile))
    config = dict(TINY_LLAMA)
    if manifest is not None:
        config["extras"] = {"manifest": "extras/manifest.json"}
        (folder / "extras").mkdir(exist_ok=True)
        parts = {"kv_config": manifest if manifest != {} else None}
        whole = {"format": "beam", "version": 2, "parts": parts}
        (folder / "extras" / "manifest.json").write_text(json.dumps(whole))
    (folder / "config.json").write_text(json.dumps(config))
    return folder


def package(folder, profile=SHIPPED, **entry):
    checkpoint(folder, SHIPS, profile=profile)
    entry = {"file": SHIPS, "sha256": sha256_of(folder / SHIPS), **entry}
    return checkpoint(folder, SHIPS, manifest=entry, profile=profile)


@pytest.fixture
def serve(monkeypatch, caplog):
    """A whole start with a tiny model, or with the checkpoint's own for None:
    /health, or None for one that stops, and the log."""
    load = utils.load_model

    def run(folder, *flags, model=tiny_llama):
        served = []
        monkeypatch.setattr(utils, "load_tokenizer", lambda *a, **k: StubTokenizer())
        built = load if model is None else lambda *a, **k: (model(), {})
        monkeypatch.setattr(utils, "load_model", built)
        monkeypatch.setattr(server, "serve", lambda s, host, port: served.append(s))
        # The stub's template writes no text beside a call, and a start says so.
        caplog.set_level("ERROR", logger="mlx_beam.api.turns")
        caplog.clear()
        argv = ["serve", "--model", str(folder), "--port", free_port(), *flags]
        with caplog.at_level("INFO"):
            code = cli.main(argv)
        assert (code == 0) == bool(served) and code in (0, 3)
        return served[0].health() if served else None, caplog.text

    return run


def policy(health):
    told = health["kv"]["policy"]
    return {name: told[name] for name in ("bits", "group_size", "layers")}


def in_use(health):
    """What the caches of the last batch were, layer by layer."""
    return [layer.get("bits") for layer in health["kv"]["applied"]]


# -- who chooses ---------------------------------------------------------------


@pytest.mark.parametrize(
    "ships, flags, made, layers, source, profile",
    [
        ("package", [], FOUR, [None, 4], "manifest", SHIPS),
        ("package", ["bundled"], FOUR, [None, 4], "flag", SHIPS),
        ("package", ["8"], {**NONE, "bits": 8}, [8, 8], "flag", None),
        ("package", ["off"], NONE, [None, None], "flag", None),
        # The manifest says that the package ships none.
        ("package without", [], NONE, [None, None], "default", None),
        ("root", [], NONE, [None, None], "default", None),
        ("root", ["bundled"], FOUR, [None, 4], "flag", "kv_config.json"),
        ("optiq", ["bundled"], FOUR, [None, 4], "flag", "optiq/kv_config.json"),
        ("nothing", [], NONE, [None, None], "default", None),
        ("nothing", ["auto"], NONE, [None, None], "default", None),
        ("nothing", ["4"], {**NONE, "bits": 4}, [4, 4], "flag", None),
    ],
)
def test_the_first_in_the_order_chooses_the_bits(
    tmp_path, serve, ships, flags, made, layers, source, profile
):
    if ships == "package":
        package(tmp_path)
    else:
        places = {"root": ["kv_config.json"], "optiq": ["optiq/kv_config.json"]}
        places["package without"] = ["kv_config.json"]
        manifest = {} if ships == "package without" else None
        checkpoint(tmp_path, *places.get(ships, []), manifest=manifest)
    health, said = serve(tmp_path, *(["--kv-bits", *flags] if flags else []))
    assert policy(health) == made and in_use(health) == layers
    told = health["kv"]["policy"]
    assert (told["source"], told["profile"]) == (source, profile)
    assert f"'source': '{source}'" in said and "WARNING" not in said
    assert "asks for a value" not in said
    # A profile that nobody asked for is named, as a draft head is.
    assert ("ships a KV profile (kv_config.json)" in said) == (
        ships == "root" and not flags
    )


@pytest.mark.parametrize("manifest", [None, {}], ids=["plain", "package"])
def test_bundled_stops_the_start_where_there_is_no_profile(tmp_path, serve, manifest):
    places = [] if manifest is None else ["kv_config.json"]
    health, said = serve(
        checkpoint(tmp_path, *places, manifest=manifest), "--kv-bits", "bundled"
    )
    assert health is None
    assert "--kv-bits bundled: this checkpoint ships no KV profile" in said


def test_a_profile_of_your_own_is_the_whole_answer(tmp_path, serve):
    """Also beside a package with one, and a layer it leaves out stays as it is."""
    own = tmp_path / "own.json"
    own.write_text(json.dumps([{"layer_idx": 0, "bits": 8}]))
    (tmp_path / "model").mkdir()
    health, _ = serve(package(tmp_path / "model"), "--kv-bits", str(own))
    assert policy(health) == {**NONE, "layers": {0: 8}} and in_use(health) == [8, None]
    told = health["kv"]["policy"]
    assert (told["source"], told["profile"]) == ("flag", str(own))
    own.write_text(json.dumps({"bits": 8, "group_size": 32, "layers": {"1": None}}))
    health, _ = serve(tmp_path / "model", "--kv-bits", str(own))
    assert in_use(health) == [8, None]
    own.write_text(json.dumps({"bits": None, "group_size": None, "prefill": None}))
    health, _ = serve(tmp_path / "model", "--kv-bits", str(own))
    assert policy(health) == NONE and health["kv"]["policy"]["source"] == "flag"


def released(monkeypatch, value):
    family = families.Family(kv_bits=families.KVBits(bits=8, released=value))
    monkeypatch.setattr(families, "by_model_type", lambda kind: family)


def test_bits_of_the_family_are_taken_once_they_are_released(
    tmp_path, serve, monkeypatch
):
    released(monkeypatch, False)
    health, _ = serve(checkpoint(tmp_path))
    assert in_use(health) == [None, None]
    released(monkeypatch, True)
    health, _ = serve(tmp_path)
    assert in_use(health) == [8, 8]
    assert health["kv"]["policy"]["source"] == "model family"
    assert in_use(serve(tmp_path, "--kv-bits", "off")[0]) == [None, None]
    assert in_use(serve(package(tmp_path))[0]) == [None, 4]


def test_released_bits_that_a_checkpoint_cannot_take_are_left_out(
    tmp_path, serve, monkeypatch
):
    """Its layers keep latent keys and values: `auto` goes on without, 8 does not."""
    released(monkeypatch, True)
    config = CLASSES["glm4_moe_lite"]["cfg"]
    (tmp_path / "config.json").write_text(json.dumps(config))

    def latent():
        return tiny_class("glm4_moe_lite")

    health, said = serve(tmp_path, model=latent)
    assert health["kv"]["policy"]["source"] == "default" and "MLA latent cache" in said
    health, said = serve(tmp_path, "--kv-bits", "8", model=latent)
    assert health is None and "--kv-bits 8: " in said
    assert said.rstrip().endswith("; leave --kv-bits out")


def test_the_reason_against_released_bits_is_one_short_line(
    tmp_path, serve, monkeypatch
):
    class Refuses(llama.Model):
        def __call__(self, inputs, cache=None, **kwargs):
            if any(hasattr(c, "bits") for c in cache or ()):
                raise TypeError("no " * 5000)
            return super().__call__(inputs, cache=cache, **kwargs)

    def refuses():
        return Refuses(llama.ModelArgs(**TINY_LLAMA))

    released(monkeypatch, True)
    monkeypatch.setattr(cli, "model_without_weights", lambda *a: refuses())
    health, said = serve(checkpoint(tmp_path), model=refuses)
    assert in_use(health) == [None, None] and "cannot take them: " in said
    assert max(map(len, said.splitlines())) < 2500


def test_no_family_is_released():
    named = {
        kind: families.by_model_type(kind).kv_bits
        for kind in ("gemma4", "gemma4_unified", "qwen3_5")
    }
    assert {(bits.bits, bits.released) for bits in named.values()} == {(8, False)}


# -- a package beam cannot follow ----------------------------------------------


@pytest.mark.parametrize(
    "broken, reason",
    [
        ({"profile": [{"layer_idx": 7, "bits": 4}]}, "names layer 7"),
        ({"profile": {"layers": {"7": None}}}, "names layer 7"),
        ({"profile": {"bits": 3}}, "bits must be one of"),
        ({"sha256": "0" * 64}, "has sha256"),
        ({"file": "extras/gone.json"}, "extras/gone.json, not found"),
        ({"file": None}, "names no file"),
        ({"file": ""}, "names no file"),
        ({"file": "extras/"}, "parts.kv_config is 'extras/', not a file name"),
        ({"file": 7}, "parts.kv_config is of type int, not a file name"),
        ({"sha256": 5}, "parts.kv_config.sha256 is no text"),
    ],
    ids=[
        "layer",
        "layer to leave",
        "bits",
        "changed",
        "missing",
        "nameless",
        "empty",
        "folder",
        "number",
        "checksum",
    ],
)
def test_a_profile_beam_cannot_follow_stops_only_who_asked_for_it(
    tmp_path, serve, broken, reason
):
    health, said = serve(package(tmp_path, **broken))
    assert in_use(health) == [None, None]
    assert health["kv"]["policy"]["source"] == "default"
    [missed] = health["package"]["not_used"]
    assert missed.startswith("parts.kv_config: ") and reason in missed
    assert missed.count("parts.kv_config: ") == 1
    assert f"package: {missed}" in said
    health, said = serve(tmp_path, "--kv-bits", "bundled")
    assert health is None and "--kv-bits bundled: " in said and reason in said


def test_a_message_shows_no_value_of_the_file(tmp_path, serve):
    """The path can be that of another file, and the log and /health go elsewhere."""
    own = tmp_path / "own.json"
    checkpoint(tmp_path)
    for text in (
        [{"token": "SECRET"}],
        [{"layer_idx": "SECRET", "bits": 4}],
        [{"layer_idx": 1, "bits": "SECRET"}],
        {"group_size": "SECRET"},
        {"layers": {"SECRET": 4}},
        {"prefill": "SECRET"},
        "SECRET",
    ):
        own.write_text(json.dumps(text))
        health, said = serve(tmp_path, "--kv-bits", str(own))
        assert health is None and str(own) in said and "SECRET" not in said


@pytest.mark.parametrize("flags", [[], ["--kv-bits", "bundled"]])
def test_a_checksum_in_capitals_is_the_same(tmp_path, serve, flags):
    package(tmp_path)
    digest = sha256_of(tmp_path / SHIPS).upper()
    health, _ = serve(package(tmp_path, sha256=digest), *flags)
    assert in_use(health) == [None, 4]


@pytest.mark.parametrize(
    "entry, reason",
    [
        (SHIPS, "parts.kv_config is 'extras/kv_config.json', no object"),
        ([SHIPS], "parts.kv_config is of type list, no object"),
        (True, "parts.kv_config is of type bool, no object"),
    ],
)
def test_an_entry_of_another_shape_is_not_taken_for_none(
    tmp_path, serve, entry, reason
):
    health, said = serve(checkpoint(tmp_path, SHIPS, manifest=entry))
    [missed] = health["package"]["not_used"]
    assert in_use(health) == [None, None] and reason in missed
    health, said = serve(tmp_path, "--kv-bits", "bundled")
    assert health is None and reason in said


def test_the_file_in_the_root_comes_before_the_one_in_optiq(tmp_path, serve):
    checkpoint(tmp_path, "kv_config.json")
    checkpoint(tmp_path, "optiq/kv_config.json", profile={"bits": 8})
    health, _ = serve(tmp_path, "--kv-bits", "bundled")
    assert health["kv"]["policy"]["profile"] == "kv_config.json"
    assert in_use(health) == [None, 4]


@pytest.mark.parametrize("word", ["bundled", "FILE", "8"])
def test_groups_that_do_not_fit_name_the_way_out(tmp_path, serve, word):
    """--kv-group-size is one only beside a number of bits."""
    profile = {"bits": 8, "group_size": 128}
    own = tmp_path / "own.json"
    own.write_text(json.dumps(profile))
    package(tmp_path, profile)
    flags = {"bundled": ["bundled"], "FILE": [str(own)]}
    said = serve(
        tmp_path, "--kv-bits", *flags.get(word, ["8", "--kv-group-size", "128"])
    )[1].rstrip()
    assert "size 128 does not divide the 64 values" in said and "64 does; " in said
    if word == "8":
        assert said.endswith("; set --kv-group-size 64, or leave --kv-bits out")
    else:
        assert said.endswith(
            "; change group_size in the profile, or leave --kv-bits out"
        )


# -- a model that only its weights make whole ----------------------------------


class NeedsAValue(llama.Model):
    """Its forward asks for a value, so no trace comes to the end, and its attention
    reads no quantized cache."""

    def __call__(self, inputs, cache=None, **kwargs):
        assert inputs.sum().item() >= 0
        if any(hasattr(c, "bits") for c in cache or ()):
            raise TypeError("no quantized cache")
        return super().__call__(inputs, cache=cache, **kwargs)


def needs_a_value():
    model = NeedsAValue(llama.ModelArgs(**TINY_LLAMA))
    mx.eval(model.parameters())
    return model


@pytest.mark.parametrize("kind", ["code of its own", "a layer to leave", "a value"])
def test_what_only_the_loaded_model_shows_leaves_the_order_as_it_is(
    tmp_path, serve, monkeypatch, kind
):
    """The package's profile gives way, the operator's word stops the start: before
    the engine starts, and with the reason."""
    flags, model = [], tiny_llama
    if kind == "a value":
        package(tmp_path)
        model, reason = needs_a_value, "cannot read a quantized KV cache"
        monkeypatch.setattr(cli, "model_without_weights", lambda *a: needs_a_value())
    else:
        profile = [{"layer_idx": 7, "bits": 4}]
        if kind == "a layer to leave":
            profile = {"layers": {"7": None}}
        package(tmp_path, profile)
        config = json.loads((tmp_path / "config.json").read_text())
        own = {**config, "model_file": "own.py"}
        (tmp_path / "config.json").write_text(json.dumps(own))
        flags, reason = ["--trust-remote-code"], "names layer 7"
    health, said = serve(tmp_path, *flags, model=model)
    assert in_use(health) == [None, None]
    assert health["kv"]["policy"]["source"] == "default"
    [missed] = health["package"]["not_used"]
    assert missed.startswith("parts.kv_config: ") and reason in missed
    assert said.count(f"package: {missed}") == 1 and "Traceback" not in said
    assert said.count("asks for a value") == (kind == "a value")
    health, said = serve(tmp_path, *flags, "--kv-prefill", "quantized", model=model)
    assert health is None
    assert "--kv-prefill quantized has no effect: no layer of the KV cache" in said
    # A layer to leave asks for no bits, whatever the model says of it.
    assert (reason in said) == (kind != "a layer to leave")
    health, said = serve(tmp_path, *flags, "--kv-bits", "bundled", model=model)
    assert health is None and "--kv-bits bundled: " in said and reason in said
    assert "worker" not in said


class OneAtATime(llama.Model):
    """Its attention reads a quantized cache, and writes one token at a time to it."""

    asks = False

    def __call__(self, inputs, cache=None, **kwargs):
        # A trace ends here: only the loaded model tells.
        assert not self.asks or inputs.sum().item() >= 0
        if inputs.shape[1] > 1 and any(hasattr(c, "bits") for c in cache or ()):
            raise TypeError("one token at a time")
        return super().__call__(inputs, cache=cache, **kwargs)


class OneAtATimeByValue(OneAtATime):
    asks = True


@pytest.mark.parametrize("built", [OneAtATime, OneAtATimeByValue])
@pytest.mark.parametrize("named", ["manifest", "profile", "flag"])
def test_a_quantized_prefill_that_the_model_cannot_take(
    tmp_path, serve, monkeypatch, named, built
):
    """The package's profile gives way with its reason; who asked for it stops."""

    def model():
        made = built(llama.ModelArgs(**TINY_LLAMA))
        mx.eval(made.parameters())
        return made

    monkeypatch.setattr(cli, "model_without_weights", lambda *a: model())
    profile = {"group_size": 32, "layers": {"1": 4}}
    if named == "profile":
        profile["prefill"] = "quantized"
    measured = {"mode": "quantized"} if named == "manifest" else None
    package(tmp_path, profile, prefill=measured)
    reason = "this model takes no quantized prefill, only exact"
    if named == "flag":
        health, said = serve(tmp_path, "--kv-prefill", "quantized", model=model)
        assert health is None and "--kv-prefill quantized has no effect: " in said
        assert reason in said and "worker" not in said
    else:
        health, said = serve(tmp_path, model=model)
        assert health is not None, said
        assert in_use(health) == [None, None]
        assert health["kv"]["policy"]["source"] == "default"
        [missed] = health["package"]["not_used"]
        assert missed.startswith(f"parts.kv_config: {reason}")
        assert f"package: {missed}" in said
        health, said = serve(tmp_path, "--kv-bits", "bundled", model=model)
        assert health is None and f"--kv-bits bundled: {reason}" in said
    # The mode is what it cannot take, not the bits.
    health, _ = serve(tmp_path, "--kv-prefill", "exact", model=model)
    assert in_use(health) == [None, 4]


OWN_CODE = """
import functools

import mlx.core as mx

from mlx_beam._vendor.mlx_lm.models import llama
from mlx_beam._vendor.mlx_lm.models.cache import KVCache
from mlx_beam._vendor.mlx_lm.models.llama import ModelArgs

TABLES = {{}}


@functools.lru_cache
def table():
    return mx.arange(1) * 0.0


class Model(llama.Model):
{body}
"""
KEEPS_A_TABLE = """
    def __call__(self, inputs, cache=None, **kwargs):
        TABLES.setdefault("zero", mx.arange(1) * 0.0)
        out = super().__call__(inputs, cache=cache, **kwargs)
        return out + table() + TABLES["zero"]
"""
READS_NO_QUANTIZED_CACHE = """
    def __call__(self, inputs, cache=None, **kwargs):
        length = inputs.shape[1]
        table = TABLES.setdefault(length, mx.arange(length)[:, None] * 0.0)
        if any(hasattr(c, "bits") for c in cache or ()):
            raise TypeError("no quantized cache")
        return super().__call__(inputs, cache=cache, **kwargs) + table
"""
CACHES_IN_A_TUPLE = """
    def make_cache(self):
        return tuple(KVCache() for _ in range(2))
"""


def with_code_of_its_own(folder, body):
    """A package with a profile whose model is built, and loaded, by its own code."""
    config = json.loads((package(folder) / "config.json").read_text())
    own = {**config, "model_file": "own.py"}
    (folder / "config.json").write_text(json.dumps(own))
    (folder / "own.py").write_text(OWN_CODE.format(body=body))
    weights = dict(tree_flatten(tiny_llama().parameters()))
    mx.save_safetensors(str(folder / "model.safetensors"), weights)
    return folder


@pytest.mark.parametrize(
    "flags, bits", [([], [None, 4]), (["--kv-bits", "8"], [8, 8])], ids=["auto", "8"]
)
def test_a_table_that_the_model_s_code_keeps_reaches_the_engine(
    tmp_path, serve, flags, bits
):
    """It is made by the first forward, on another thread than the engine's."""
    folder = with_code_of_its_own(tmp_path, KEEPS_A_TABLE)
    health, _ = serve(folder, "--trust-remote-code", *flags, model=None)
    assert in_use(health) == bits


@pytest.mark.parametrize(
    "body",
    [CACHES_IN_A_TUPLE, READS_NO_QUANTIZED_CACHE],
    ids=["caches in a tuple", "no quantized cache"],
)
def test_whatever_the_model_s_code_raises_is_a_reason(tmp_path, serve, body):
    """Also behind a table for the length of a step, which the engine takes next."""
    folder = with_code_of_its_own(tmp_path, body)
    health, said = serve(folder, "--trust-remote-code", model=None)
    assert health is not None, said
    assert in_use(health) == [None, None]
    [missed] = health["package"]["not_used"]
    assert missed.startswith("parts.kv_config: ") and "TypeError" in missed
    flags = ["--trust-remote-code", "--kv-bits", "8"]
    health, said = serve(folder, *flags, model=None)
    assert health is None and "--kv-bits 8: " in said and "TypeError" in said


def test_a_model_type_that_is_no_text_is_no_family(tmp_path, serve):
    folder = with_code_of_its_own(tmp_path, "    pass")
    config = json.loads((folder / "config.json").read_text())
    for kind in (["llama"], {"a": 1}, 5):
        (folder / "config.json").write_text(json.dumps({**config, "model_type": kind}))
        health, _ = serve(folder, "--trust-remote-code", model=None)
        assert in_use(health) == [None, 4]


def test_a_profile_that_the_loaded_model_carries_is_in_use(tmp_path, serve):
    package(tmp_path, prefill={"mode": "of_tomorrow"})
    config = json.loads((tmp_path / "config.json").read_text())
    (tmp_path / "config.json").write_text(
        json.dumps({**config, "model_file": "own.py"})
    )
    health, said = serve(tmp_path, "--trust-remote-code")
    assert in_use(health) == [None, 4]
    # Decided twice, told once.
    [missed] = health["package"]["not_used"]
    assert "of_tomorrow" in missed and said.count("of_tomorrow") == 1


# -- layers that a profile names and that cannot take the bits ----------------

# Of six layers the third and the sixth read the whole context, the others a window.
# OptiQ's converter measures each layer and names them all.
GEMMA4 = dict(model_type="gemma4", vocab_size=64, text_config=GEMMA4_MEROMERO)
EVERY_LAYER = [
    {"layer_idx": i, "bits": 8 if i % 3 == 2 else 4, "group_size": 64} for i in range(6)
]
IN_USE = [None, None, 8, None, None, 8]


def tiny_gemma4():
    mx.random.seed(0)
    model = gemma4.Model(gemma4.ModelArgs.from_dict(GEMMA4))
    mx.eval(model.parameters())
    return model


def of_class(folder, config):
    """The folder's config.json for another model, its package manifest still named."""
    shipped = json.loads((folder / "config.json").read_text())
    extras = {k: v for k, v in shipped.items() if k == "extras"}
    (folder / "config.json").write_text(json.dumps(config | extras))


@pytest.mark.parametrize("prefill", ["exact", "quantized"])
@pytest.mark.parametrize("way", ["manifest", "bundled", "file"])
def test_windows_that_a_profile_names_keep_full_precision_with_a_notice(
    tmp_path, serve, way, prefill
):
    if way == "manifest":
        package(tmp_path, EVERY_LAYER)
    else:
        checkpoint(tmp_path, "kv_config.json", profile=EVERY_LAYER)
    of_class(tmp_path, GEMMA4)
    word = {"manifest": "auto", "file": str(tmp_path / "kv_config.json")}.get(way, way)
    flags = ["--kv-bits", word, "--kv-prefill", prefill]
    health, said = serve(tmp_path, *flags, model=tiny_gemma4)
    assert in_use(health) == IN_USE
    notice = health["kv"]["notice"]
    assert "4 of the 6 layers" in notice and "(sliding window)" in notice
    assert "more memory than the profile says" in notice
    assert said.count(notice) == 1


def test_bits_for_all_layers_need_no_notice_of_the_windows(tmp_path, serve):
    (tmp_path / "config.json").write_text(json.dumps(GEMMA4))
    health, said = serve(tmp_path, "--kv-bits", "8", model=tiny_gemma4)
    assert in_use(health) == IN_USE and health["kv"]["notice"] is None
    assert "keep full precision" not in said


@pytest.mark.parametrize("word", ["auto", "bundled", "file"])
def test_a_recurrent_layer_that_a_profile_names_is_told_with_the_reason(
    tmp_path, serve, word
):
    """The profile that the package brings goes unused, with the reason; one that was
    asked for stops the start."""
    package(tmp_path, [{"layer_idx": i, "bits": 8, "group_size": 32} for i in range(2)])
    of_class(tmp_path, CLASSES["granitemoehybrid"]["cfg"])
    health, said = serve(
        tmp_path,
        "--kv-bits",
        str(tmp_path / SHIPS) if word == "file" else word,
        model=lambda: tiny_class("granitemoehybrid"),
    )
    assert "recurrent state; layers [0]" in said
    if word != "auto":
        assert health is None
        return
    [missed] = health["package"]["not_used"]
    assert "recurrent state; layers [0]" in missed and not any(in_use(health))


def notice_of(model, **bits):
    with Engine(model, kv_policy=KVPolicy(**bits)) as engine:
        kv = engine.health()["kv"]
    return [layer.get("bits") for layer in kv["applied"]], kv["notice"]


def test_bits_for_all_layers_with_an_exception_that_is_named():
    """What is named counts, whatever holds for the others: a window gets a notice, a
    recurrent layer stops the start."""
    used, notice = notice_of(tiny_gemma4(), bits=8, layers={0: 4, 2: 4})
    assert used == [None, None, 4, None, None, 8]
    assert notice.startswith("1 of the 2 layers") and "(sliding window)" in notice
    with pytest.raises(EngineDead, match=r"for 4 bits .*recurrent state; layers \[0\]"):
        notice_of(tiny_class("granitemoehybrid"), bits=8, group_size=32, layers={0: 4})


def test_a_refusal_gives_each_layer_its_bits_and_its_reason():
    model = tiny_class("nemotron_h")
    layers = {0: 8, 1: 4, 2: 8, 3: 8}
    with pytest.raises(EngineDead) as dead:
        notice_of(model, layers=layers, group_size=32)
    assert (
        "asks for 8 bits on 2 layer(s) the model cannot serve quantized (no attention; "
        "layers [0, 2]), and for 4 bits on 1 layer(s) the model cannot serve quantized "
        "(recurrent state; layers [1])"
    ) in str(dead.value)


class OfItsOwn(KVCache):
    """A cache class that beam does not know."""


def test_a_named_layer_with_a_cache_of_its_own_keeps_full_precision(monkeypatch):
    model = tiny_llama()

    def make_cache(self):
        return [OfItsOwn(), KVCache()]

    monkeypatch.setattr(llama.Model, "make_cache", make_cache, raising=False)
    used, notice = notice_of(model, layers={0: 8, 1: 8}, group_size=32)
    assert used == [None, 8]
    assert notice.startswith("1 of the 2 layers") and "(OfItsOwn cache)" in notice


# -- when a layer becomes quantized --------------------------------------------


@pytest.mark.parametrize(
    "profile, measured, flags, made",
    [
        (SHIPPED, "quantized", [], ("quantized", "manifest")),
        (SHIPPED, "quantized", ["--kv-bits", "bundled"], ("quantized", "manifest")),
        (SHIPPED, "quantized", ["--kv-prefill", "exact"], ("exact", "flag")),
        # Measured for the package's profile, not for these bits.
        (SHIPPED, "quantized", ["--kv-bits", "8"], ("exact", "default")),
        (SHIPPED, None, [], ("exact", "default")),
        (SHIPPED, None, ["--kv-prefill", "quantized"], ("quantized", "flag")),
        ({"bits": 8, "prefill": "quantized"}, "exact", [], ("quantized", "profile")),
    ],
)
def test_the_first_in_the_order_chooses_the_prefill(
    tmp_path, serve, profile, measured, flags, made
):
    package(tmp_path, profile, prefill=measured and {"mode": measured})
    health, _ = serve(tmp_path, *flags)
    told = health["kv"]["policy"]
    assert (told["prefill"], told["prefill_source"]) == made
    applied = {c["prefill"] for c in health["kv"]["applied"] if "bits" in c}
    assert applied == {made[0]}


def test_the_file_of_the_package_brings_its_measured_prefill(tmp_path, serve):
    """Also by its path or a copy: the same bytes are what was measured. A profile
    of your own is another, and so is the package's once it is edited."""
    folder = tmp_path / "model"
    folder.mkdir()
    package(folder, prefill={"mode": "quantized"})
    copy, own = tmp_path / "copy.json", tmp_path / "own.json"
    copy.write_bytes((folder / SHIPS).read_bytes())
    own.write_text(json.dumps([{"layer_idx": 0, "bits": 4, "group_size": 32}]))

    def prefill(file):
        told = serve(folder, "--kv-bits", str(file))[0]["kv"]["policy"]
        assert told["source"] == "flag"
        return told["prefill"], told["prefill_source"]

    assert prefill(folder / SHIPS) == ("quantized", "manifest")
    assert prefill(copy) == ("quantized", "manifest")
    assert prefill(own) == ("exact", "default")
    (folder / SHIPS).write_bytes(own.read_bytes())
    assert prefill(folder / SHIPS) == ("exact", "default")


@pytest.mark.parametrize("flags", [[], ["--kv-bits", SHIPS]], ids=["auto", "its path"])
def test_what_is_checked_of_a_profile_is_what_is_used(
    tmp_path, serve, monkeypatch, flags
):
    """Another file takes its place as soon as it has been opened."""
    package(tmp_path, prefill={"mode": "quantized"})
    profile, other = tmp_path / SHIPS, tmp_path / "other.json"
    other.write_text(json.dumps({"bits": 8}))
    opened = io.open

    def replacing(file, *args, **kwargs):
        handle = opened(file, *args, **kwargs)
        if str(file) == str(profile) and other.exists():
            os.replace(other, profile)
        return handle

    monkeypatch.setattr(builtins, "open", replacing)
    monkeypatch.setattr(io, "open", replacing)
    flags = [str(profile) if flag == SHIPS else flag for flag in flags]
    health, _ = serve(tmp_path, *flags)
    assert not other.exists() and in_use(health) == [None, 4]
    told = health["kv"]["policy"]
    assert (told["prefill"], told["prefill_source"]) == ("quantized", "manifest")
    assert health["package"]["not_used"] == []


@pytest.mark.parametrize("measured", ["quantized", ["quantized"], 1])
def test_a_measured_prefill_of_another_shape_is_reported(tmp_path, serve, measured):
    health, _ = serve(package(tmp_path, prefill=measured))
    assert in_use(health) == [None, 4]
    assert health["kv"]["policy"]["prefill"] == "exact"
    [missed] = health["package"]["not_used"]
    assert missed.startswith("parts.kv_config.prefill: ") and "no object" in missed


# -- one question, one answer --------------------------------------------------


@pytest.mark.parametrize("word", [None, "auto", "bundled", "off", "FILE"])
def test_the_group_size_belongs_to_a_number_of_bits(tmp_path, serve, word):
    """A profile names its own."""
    file = tmp_path / "own.json"
    file.write_text(json.dumps(SHIPPED))
    (tmp_path / "model").mkdir()
    folder = package(tmp_path / "model")
    flags = [] if word is None else ["--kv-bits", str(file) if word == "FILE" else word]
    health, said = serve(folder, *flags, "--kv-group-size", "32")
    assert health is None
    assert "--kv-group-size 32 has no effect without --kv-bits 4 or 8" in said
    health, _ = serve(folder, "--kv-bits", "8", "--kv-group-size", "32")
    assert policy(health) == {"bits": 8, "group_size": 32, "layers": {}}


def test_a_prefill_mode_without_bits(tmp_path, serve):
    """Refused, whether the flags alone say that nothing is quantized or only the
    checkpoint does."""
    checkpoint(tmp_path)
    health, said = serve(tmp_path, "--kv-bits", "off", "--kv-prefill", "quantized")
    assert health is None and "--kv-prefill quantized has no effect without" in said
    health, said = serve(tmp_path, "--kv-prefill", "quantized")
    assert health is None
    assert "--kv-prefill quantized has no effect: no layer of the KV cache" in said
    assert in_use(serve(tmp_path, "--kv-prefill", "exact")[0]) == [None, None]


@pytest.mark.parametrize("value", ["3", "16", "-8", "8.0"])
def test_a_number_that_is_no_choice_is_refused(value, capsys):
    with pytest.raises(SystemExit) as refused:
        cli.main(["serve", "--model", "x", f"--kv-bits={value}"])
    assert refused.value.code == 2
    assert "argument --kv-bits: must be 4 or 8" in capsys.readouterr().err


def test_a_word_that_is_none_is_taken_for_a_file(tmp_path, serve):
    health, said = serve(checkpoint(tmp_path), "--kv-bits", "bundle")
    assert health is None
    assert "--kv-bits bundle: no such file; it takes auto, bundled, 4, 8, off" in said


@pytest.mark.parametrize(
    "text, said",
    [
        ('{"bits": 4, "layers": [1, 2]}', "expected an object"),
        ("8", "expected an object"),
        ("{oops", "own.json: "),
        ("[7]", "entry 1 of the list is no object"),
        ('[{"bits": 4}]', "entry 1 of the list needs a whole number as layer_idx"),
        ('[{"layer_idx": 1}]', "bits in entry 1 of the list must be one of"),
        ('[{"layer_idx": 1, "bits": null}]', "bits in entry 1 of the list must be"),
        ('{"layers": {"one": 4}}', "a name in layers is no number of a layer"),
        ('{"layers": {"1": 5}}', "layers, 1 must be one of"),
        ("[" * 100_000, "own.json: "),
        (
            '[{"layer_idx": 0, "bits": 4, "group_size": 32},'
            ' {"layer_idx": 1, "bits": 4, "group_size": 64}]',
            "one group size",
        ),
        ('{"bits": 8, "prefill": "later"}', "prefill must be one of"),
        *(
            (f'[{{"layer_idx": {index}, "bits": 4}}]', "a whole number as layer_idx")
            for index in ("Infinity", "1e999", "NaN", "1.0", "true", '"1"', "null")
        ),
    ],
)
def test_a_profile_that_is_none_stops_the_start(tmp_path, serve, text, said):
    own = tmp_path / "own.json"
    own.write_text(text)
    health, log = serve(checkpoint(tmp_path), "--kv-bits", str(own))
    assert health is None and str(own) in log and said in log


def test_who_chose_the_bits_does_not_part_the_prompt_cache():
    """The same layout is the same folder on disk, also that of an earlier start."""
    identity = dict.fromkeys(("model", "mlx", "engine", "mlx_lm"))

    def kv(policy):
        return persist.namespace_parts(identity, policy, None)["kv"]["policy"]

    plain = kv(KVPolicy(bits=8))
    assert plain == {"bits": 8, "group_size": 64, "layers": {}, "prefill": "exact"}
    assert plain == kv(KVPolicy(bits=8, source="flag", prefill_source="flag"))
    assert plain == kv(KVPolicy(bits=8, source="manifest", profile=SHIPS))

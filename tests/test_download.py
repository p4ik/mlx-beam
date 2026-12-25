"""What a start fetches from the Hub, asked of the real client library against a
Hub on this machine; and what it says when a file is missing."""

import json
import logging
import shutil
import socket

import mlx.core as mx
import pytest
from huggingface_hub import HfApi, constants
from huggingface_hub.errors import IncompleteSnapshotError
from mlx.utils import tree_flatten

from mlx_beam import cli, download, modalities
from mlx_beam._vendor.mlx_lm import utils
from tests.hub import FIRST, SECOND, Hub, serving
from tests.stub_tokenizer import StubTokenizer
from tests.test_quantized_kv import TINY_LLAMA, tiny_llama
from tests.test_speculative import MANIFEST_HEAD

HEAD, IMAGES = "mtp/weights.safetensors", "optiq/vision.safetensors"
SHARDS = [f"model-0000{i}-of-00002.safetensors" for i in (1, 2)]
WEIGHTS = {*SHARDS, HEAD, IMAGES, "audio.safetensors", "consolidated.safetensors"}
GENERATION = "generation_config.json"


class AtTheWeights(BaseException):
    """The start came as far as reading the weights; no error of the load, which
    the start would explain."""


class Tower:
    """An installed image package that serves every checkpoint."""

    needs = staticmethod(lambda config: ("input_embeddings",))
    supports = staticmethod(lambda config: True)


class Demanding(Tower):
    needs = staticmethod(lambda config: ("layer_hook",))


def fill(hub, commit=FIRST, manifest=False):
    """A checkpoint with every kind of weight file: two shards, a draft head, an
    image part, one of another modality and a copy in another format."""
    config = {**TINY_LLAMA, "mtp_file": HEAD}
    if manifest:
        config["extras"] = {"manifest": "extras/manifest.json"}
        parts = {
            "mtp": {"file": HEAD},
            "vision": {"file": IMAGES},
            "audio": {"file": "audio.safetensors"},
        }
        hub.put("extras/manifest.json", {**MANIFEST_HEAD, "parts": parts}, commit)
    hub.put("config.json", config, commit)
    named = [*SHARDS, HEAD, IMAGES]
    index = {"weight_map": {f"tensor.{i}": name for i, name in enumerate(named)}}
    hub.put("model.safetensors.index.json", index, commit)
    hub.put("tokenizer.json", {}, commit)
    hub.put("README.md", "read me", commit)
    for name in WEIGHTS:
        hub.put(name, f"{name} of {commit}", commit)


@pytest.fixture
def hub(tmp_path, monkeypatch):
    hub = Hub(tmp_path / "hub")
    fill(hub)
    with serving(hub, monkeypatch, tmp_path / "cache"):
        yield hub


@pytest.fixture
def offline(tmp_path, monkeypatch):
    """The checkpoint as an earlier start left it, and no Hub any more; gives the
    folder of the snapshot."""
    hub = Hub(tmp_path / "hub")
    fill(hub)
    with serving(hub, monkeypatch, tmp_path / "cache"):
        monkeypatch.setattr(modalities, "_registered", [Tower])
        folder = download.fetch_config("org/model")
        download.fetch_without_weights("org/model", folder)
        download.fetch_weights("org/model", folder, bare_model=None, drafts=False)
    assert (folder / IMAGES).is_file()
    return folder


@pytest.fixture
def start(monkeypatch, caplog):
    """`beam serve org/model` up to the weights: the folder it would read them
    from, or the reason it stopped."""

    def weights(path, **kwargs):
        raise AtTheWeights(path)

    monkeypatch.setattr(utils, "load_tokenizer", lambda *a, **k: StubTokenizer())
    monkeypatch.setattr(utils, "load_model", weights)
    monkeypatch.setattr(modalities, "entry_points", lambda group: [])

    def run(*flags, model="org/model"):
        with socket.socket() as free:
            free.bind(("127.0.0.1", 0))
            port = str(free.getsockname()[1])
        caplog.clear()
        with caplog.at_level(logging.WARNING):
            code = cli.main(["serve", "--model", model, "--port", port, *flags])
        assert code == 3
        return caplog.records[-1].getMessage()

    return run


def fetched(hub):
    return {name for name in hub.sent if name in WEIGHTS}


def at_the_weights(start, *flags):
    with pytest.raises(AtTheWeights) as reached:
        start(*flags)
    return reached.value.args[0]


# -- what is fetched ----------------------------------------------------------


@pytest.mark.parametrize("manifest", [False, True], ids=["index", "manifest"])
def test_the_image_part_comes_only_with_a_package_that_serves_it(
    hub, start, monkeypatch, manifest
):
    """The draft head comes in any case: no package is needed for it."""
    fill(hub, manifest=manifest)
    at_the_weights(start)
    assert fetched(hub) == {*SHARDS, HEAD}
    hub.sent.clear()
    # Installed later: the next start fetches that part, and nothing else.
    monkeypatch.setattr(modalities, "_registered", [Tower])
    folder = at_the_weights(start)
    assert hub.sent == [IMAGES] and (folder / IMAGES).is_file()


def test_an_image_part_that_only_the_index_names_comes_too(hub, start, monkeypatch):
    """The image package looks for it there. What the manifest says is another
    part does not come with it."""
    parts = {
        "mtp": {"file": HEAD},
        "vision": None,
        "audio": {"file": "audio.safetensors"},
    }
    fill(hub, manifest=True)
    hub.put("extras/manifest.json", {**MANIFEST_HEAD, "parts": parts})
    named = [*SHARDS, HEAD, IMAGES, "audio.safetensors"]
    index = {"weight_map": {f"tensor.{i}": name for i, name in enumerate(named)}}
    hub.put(download.INDEX, index)
    monkeypatch.setattr(modalities, "_registered", [Tower])
    at_the_weights(start)
    assert fetched(hub) == {*SHARDS, HEAD, IMAGES}


def test_an_image_part_in_two_files_comes_whole(hub, start, monkeypatch):
    """The manifest names the tower, the index the projector too; the image
    package reads what the index names."""
    images = pytest.importorskip("mlx_beam_vision.weights")
    projector = "optiq/projector.safetensors"
    fill(hub, manifest=True)
    files = {
        "tower.a": IMAGES,
        "projector.a": projector,
        "audio.a": "audio.safetensors",
    }
    hub.put(download.INDEX, {"weight_map": files})
    for name, file in files.items():
        mx.save_safetensors(str(hub.root / FIRST / file), {name: mx.zeros((2,))})
    monkeypatch.setattr(modalities, "_registered", [Tower])
    folder = at_the_weights(start)
    assert fetched(hub) == {*SHARDS, HEAD, IMAGES} and projector in hub.sent
    tensors, read, _ = images.load_prefixed(folder, ("tower.", "projector."))
    assert set(tensors) == {"tower.a", "projector.a"}
    assert read == sorted([IMAGES, projector])


def test_the_weights_of_the_model_come_from_the_root_alone(hub, start):
    """The loader reads no other folder."""
    hub.put("model-archive/model.safetensors", "older weights")
    hub.put("models/8bit.safetensors", "other weights")
    at_the_weights(start)
    assert {n for n in hub.sent if n.endswith(".safetensors")} == {*SHARDS, HEAD}


def test_a_name_is_a_name_and_no_pattern(hub, start):
    named = "mtp/w[1].safetensors"
    hub.put("config.json", {**TINY_LLAMA, "mtp_file": named})
    hub.put(named, "the head")
    hub.put("mtp/w1.safetensors", "what the name matches as a pattern")
    folder = at_the_weights(start)
    assert (folder / named).read_text() == "the head"
    assert [n for n in hub.sent if n.startswith("mtp/")] == [named]


def test_a_package_this_model_cannot_serve_fetches_nothing(hub, start, monkeypatch):
    monkeypatch.setattr(modalities, "_registered", [Demanding])
    at_the_weights(start)
    assert IMAGES not in fetched(hub)


def test_a_complete_checkpoint_is_not_asked_for_again(hub, start):
    at_the_weights(start)
    before = hub.requests
    hub.sent.clear()
    at_the_weights(start)
    # The newest commit of the branch, and no more.
    assert hub.requests == before + 1 and hub.sent == []


def test_every_file_comes_from_the_commit_of_the_first(hub, start, monkeypatch):
    """The branch moves while the start still looks at config.json."""
    fill(hub, SECOND)
    real = download.fetch_config

    def and_the_branch_moves(model):
        folder = real(model)
        hub.head = SECOND
        return folder

    monkeypatch.setattr(download, "fetch_config", and_the_branch_moves)
    folder = at_the_weights(start)
    assert folder.name == FIRST
    for name in (*SHARDS, HEAD):
        assert (folder / name).read_text() == f"{name} of {FIRST}"


@pytest.mark.parametrize("parent, name", [("cache", FIRST), ("snapshots", FIRST + "0")])
def test_a_folder_not_named_after_a_commit_is_asked_for_whole(
    tmp_path, monkeypatch, parent, name
):
    """Only the Hub cache's `snapshots/<commit>` tells what a file there is."""
    folder = tmp_path / parent / name
    folder.mkdir(parents=True)
    asked = []

    def fetch(repo, revision=None, allow_patterns=None):
        asked.append((repo, revision, allow_patterns))
        return str(folder)

    monkeypatch.setattr(utils, "snapshot_download", fetch)
    assert download.fetch_without_weights("org/model", folder) == folder
    assert asked == [("org/model", None, download.WITHOUT_WEIGHTS)]


def test_one_error_of_the_hub_ends_no_start(hub, start):
    """It answered, so the library is asked, which tries again."""
    hub.errors = [503, 503]
    at_the_weights(start)
    assert hub.errors == [] and fetched(hub) == {*SHARDS, HEAD}


@pytest.mark.parametrize("fault, size", [("breaks", 1), ("slow_s", 2)])
def test_one_broken_connection_or_slow_answer_ends_no_start(
    hub, start, monkeypatch, fault, size
):
    """The Hub is asked again, each time with the limit the user set."""
    monkeypatch.setattr(constants, "HF_HUB_ETAG_TIMEOUT", 1)
    config, ask, limits = download.fetch_config, HfApi.repo_info, []

    def and_then_the_fault(model):
        folder = config(model)
        setattr(hub, fault, size)
        return folder

    def noted(self, *repo, revision=None, timeout=None, **kwargs):
        if revision == FIRST:
            limits.append(timeout)
        return ask(self, *repo, revision=revision, timeout=timeout, **kwargs)

    monkeypatch.setattr(download, "fetch_config", and_then_the_fault)
    monkeypatch.setattr(HfApi, "repo_info", noted)
    at_the_weights(start)
    assert fetched(hub) == {*SHARDS, HEAD}
    # Twice for the small files, once for the weights.
    assert limits == [1, 1, 1]


@pytest.mark.parametrize("value", [["x"], {"b": 1}, 5, None])
def test_an_index_with_no_file_for_the_head_is_done_without(hub, start, value):
    hub.put("config.json", TINY_LLAMA)
    hub.put(download.INDEX, {"weight_map": {"mtp.a": value}})
    at_the_weights(start)
    said = start("--draft-model", "bundled")
    assert said.startswith("--draft-model bundled: ") and download.INDEX in said


# An index the loader of the model never reads.
BROKEN = ["{broken", "[]", '{"weight_map": null}', '{"weight_map": []}']
BROKEN += [json.dumps({"weight_map": {"a": entry}}) for entry in (5, None, ["x"])]


@pytest.mark.parametrize("index", BROKEN)
def test_a_broken_index_is_done_without(hub, start, monkeypatch, caplog, index):
    hub.put(download.INDEX, index)
    monkeypatch.setattr(modalities, "_registered", [Tower])
    at_the_weights(start)
    assert fetched(hub) == {*SHARDS, HEAD}
    assert download.INDEX in caplog.text and "without the index" in caplog.text


# -- what is missing ----------------------------------------------------------


def without_a_listing(folder, monkeypatch):
    """The snapshot in a cache as a library of an earlier version left it. A copy,
    since the library remembers the listing of a cache it has read."""
    cache = folder.parents[2]
    copy = cache.with_name("older")
    shutil.copytree(cache, copy, symlinks=True, ignore=shutil.ignore_patterns("trees"))
    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(copy))
    return copy / folder.relative_to(cache)


@pytest.mark.parametrize("listing", [True, False], ids=["listing", "no-listing"])
def test_a_complete_checkpoint_starts_without_the_hub(
    offline, start, monkeypatch, listing
):
    waited = []
    monkeypatch.setattr("time.sleep", waited.append)
    if not listing:
        offline = without_a_listing(offline, monkeypatch)
    assert at_the_weights(start) == offline
    assert sum(waited) < 1


@pytest.mark.parametrize("listing", [True, False], ids=["listing", "no-listing"])
def test_a_missing_head_is_named_at_once_where_it_was_asked_for(
    offline, start, monkeypatch, listing
):
    waited = []
    monkeypatch.setattr("time.sleep", waited.append)
    if not listing:
        offline = without_a_listing(offline, monkeypatch)
    (offline / HEAD).unlink()
    said = start("--draft-model", "bundled")
    assert HEAD in said and "no connection to the Hub" in said
    assert sum(waited) < 1


@pytest.mark.parametrize("listing", [True, False], ids=["listing", "no-listing"])
@pytest.mark.parametrize("name", [HEAD, IMAGES])
def test_a_part_the_start_can_do_without_is_missed_in_the_log(
    offline, start, monkeypatch, caplog, name, listing
):
    monkeypatch.setattr(modalities, "_registered", [Tower])
    if not listing:
        offline = without_a_listing(offline, monkeypatch)
    (offline / name).unlink()
    assert at_the_weights(start) == offline
    assert name in caplog.text and "the start goes on without" in caplog.text


def test_a_shard_that_only_the_index_knows_is_missed_in_the_log(
    offline, start, monkeypatch, caplog
):
    """The index is of another conversion: the shard never was in this one."""
    never = "model-00009-of-00009.safetensors"
    changed = {
        "config.json": TINY_LLAMA,
        download.INDEX: {"weight_map": {"mtp.a": never}},
    }
    for name, content in changed.items():
        (offline / name).unlink()
        (offline / name).write_text(json.dumps(content))
    offline = without_a_listing(offline, monkeypatch)
    assert at_the_weights(start) == offline
    assert never in caplog.text and "the start goes on without" in caplog.text
    assert never in start("--draft-model", "bundled")


def test_the_way_out_of_a_broken_generation_config_spares_other_revisions(hub, start):
    """In the cache all of them link to one file, and what is removed comes back
    with the next start: a file of its own takes the place of the link."""
    fill(hub, SECOND)
    broken = '{"temperature": 0.15,}'
    for commit in (FIRST, SECOND):
        hub.put(GENERATION, broken, commit)
        hub.head = commit
        assert "; replace the link, not its target, with a corrected file" in start()
    second = download.fetch_config("org/model") / GENERATION
    hub.head = FIRST
    folder = download.fetch_config("org/model")
    first = folder / GENERATION
    assert first.resolve() == second.resolve()
    first.unlink()
    assert GENERATION in start()
    first.unlink()
    first.write_text("{}")
    for _ in range(2):
        assert at_the_weights(start) == folder
    assert first.read_text() == "{}" and second.read_text() == broken


def test_a_file_that_is_lost_in_the_cache_comes_before_the_kernels_are_checked(
    hub, start
):
    content = '{"temperature": 0.7}'
    hub.put(GENERATION, content)
    link = at_the_weights(start) / GENERATION
    link.resolve().unlink()
    assert link.is_symlink() and not link.exists()
    at_the_weights(start, "--lookup", "--exact-verify", "kernels")
    assert link.read_text() == content


def test_a_checkpoint_gone_from_the_hub_starts_with_what_is_here(
    hub, start, monkeypatch, caplog
):
    at_the_weights(start)
    hub.unknown.add("org/model")
    monkeypatch.setattr(modalities, "_registered", [Tower])
    at_the_weights(start)
    assert "404" in caplog.text and "the start goes on without" in caplog.text


def test_a_name_in_the_checkpoint_writes_no_line_of_its_own(
    offline, start, monkeypatch, caplog
):
    config = json.loads((offline / "config.json").read_text())
    config["mtp_file"] = "mtp/x\n2026-12-24 ERROR forged \x1b[31m.safetensors"
    (offline / "config.json").unlink()
    (offline / "config.json").write_text(json.dumps(config))
    offline = without_a_listing(offline, monkeypatch)
    at_the_weights(start)
    said = [r.getMessage() for r in caplog.records if "goes on" in r.getMessage()]
    assert len(said) == 1 and "forged" in said[0] and said[0].isprintable()


@pytest.mark.parametrize("name", [SHARDS[1], "tokenizer.json"])
def test_a_missing_file_of_the_model_stops_the_start(offline, start, name):
    (offline / name).unlink()
    said = start()
    assert name in said and "not in the cache" in said


@pytest.mark.parametrize("network", [True, False], ids=["refused", "no-network"])
def test_the_error_names_the_files_and_has_its_own_class(hub, network):
    """The Hub answers and does not give the file, or nothing answers."""
    folder = download.fetch_config("org/model")
    download.fetch_without_weights("org/model", folder)
    hub.refused = {SHARDS[1]}
    if not network:
        hub.breaks = 99
    with pytest.raises(OSError) as raised:
        download.fetch_weights("org/model", folder, bare_model=None, drafts=False)
    assert isinstance(raised.value, IncompleteSnapshotError)
    assert raised.value.snapshot_path == str(folder)
    said = str(raised.value)
    assert said.startswith("--model org/model: ") and SHARDS[1] in said
    assert ("403" in said) == network == ("no connection" not in said)
    assert (SHARDS[0] in said) != network


def test_the_first_step_keeps_the_class_of_the_library(offline):
    (offline / "config.json").unlink()
    with pytest.raises(OSError) as raised:
        download.fetch_config("org/model")
    assert isinstance(raised.value, IncompleteSnapshotError)
    assert raised.value.snapshot_path == str(offline)
    assert str(raised.value).startswith("--model org/model: ")


@pytest.mark.parametrize("network", [True, False], ids=["hub", "folder"])
def test_a_head_that_nobody_has_is_missed_in_the_log(hub, start, caplog, network):
    gone = "mtp/gone.safetensors"
    hub.put("config.json", {**TINY_LLAMA, "mtp_file": gone})
    model = "org/model" if network else str(hub.root / FIRST)
    with pytest.raises(AtTheWeights):
        start(model=model)
    said = [r.getMessage() for r in caplog.records if gone in r.getMessage()]
    assert len(said) == 1 and "the start goes on without" in said[0]
    assert gone in start("--draft-model", "bundled", model=model)
    assert "goes on" not in caplog.text


def test_a_download_that_breaks_off_stops_the_start_with_a_reason(
    hub, start, monkeypatch
):
    real = utils.snapshot_download

    def broken(repo, revision=None, allow_patterns=None):
        if SHARDS[0] in allow_patterns:
            raise RuntimeError("connection lost")
        return real(repo, revision=revision, allow_patterns=allow_patterns)

    monkeypatch.setattr(utils, "snapshot_download", broken)
    said = start()
    assert said.startswith("--model org/model: ") and "connection lost" in said


def test_a_repository_that_is_not_there_stops_the_start_with_a_reason(hub, start):
    hub.unknown.add("org/gone")
    said = start(model="org/gone")
    assert said.startswith("--model org/gone: ") and "404" in said


def test_no_test_can_ask_the_hub_on_the_internet():
    assert constants.ENDPOINT == "http://127.0.0.1:9"
    assert constants.HF_HUB_DISABLE_IMPLICIT_TOKEN


def test_without_the_hub_and_the_checkpoint_the_start_says_so(
    tmp_path, start, monkeypatch
):
    with serving(Hub(tmp_path / "hub"), monkeypatch, tmp_path / "cache"):
        pass
    said = start()
    assert said.startswith("--model org/model: ") and "check your internet" in said


# -- a folder on this machine -------------------------------------------------


@pytest.fixture
def folder(tmp_path):
    """A tiny model in two shards, as a conversion writes it."""
    folder = tmp_path / "model"
    folder.mkdir()
    (folder / "config.json").write_text(json.dumps(TINY_LLAMA))
    tensors = dict(tree_flatten(tiny_llama().parameters()))
    names = sorted(tensors)
    weight_map = {}
    for shard, part in zip(SHARDS, (names[::2], names[1::2]), strict=True):
        mx.save_safetensors(str(folder / shard), {k: tensors[k] for k in part})
        weight_map.update(dict.fromkeys(part, shard))
    write_index(folder, weight_map)
    return folder


def write_index(folder, weight_map):
    index = json.dumps({"weight_map": weight_map})
    (folder / download.INDEX).write_text(index)


@pytest.fixture
def load(monkeypatch, caplog):
    """A start on a folder up to the loaded model, or the reason it stopped."""

    def past(*args, **kwargs):
        raise AtTheWeights

    monkeypatch.setattr(utils, "load_tokenizer", lambda *a, **k: StubTokenizer())
    monkeypatch.setattr(modalities, "load_frontend", past)

    def run(folder):
        with socket.socket() as free:
            free.bind(("127.0.0.1", 0))
            port = str(free.getsockname()[1])
        try:
            assert cli.main(["serve", "--model", str(folder), "--port", port]) == 3
        except AtTheWeights:
            return "loaded"
        return caplog.records[-1].getMessage()

    return run


def test_a_shard_that_is_not_there_is_named(folder, load):
    assert load(folder) == "loaded"
    (folder / SHARDS[1]).unlink()
    assert f"{SHARDS[1]} is not there" in load(folder)


def test_a_folder_without_weights_says_so(folder, load):
    for name in (*SHARDS, download.INDEX):
        (folder / name).unlink()
    assert "No safetensors found" in load(folder)


def test_an_index_of_another_conversion_stops_nothing(folder, load):
    """It names files that never were in this folder."""
    index = json.loads((folder / download.INDEX).read_text())["weight_map"]
    write_index(folder, dict.fromkeys(index, "model-00001-of-00009.safetensors"))
    assert load(folder) == "loaded"


def test_a_load_that_fails_for_another_reason_names_that_one(folder, load):
    index = json.loads((folder / download.INDEX).read_text())["weight_map"]
    write_index(folder, dict.fromkeys(index, "model-00001-of-00009.safetensors"))
    sizes = json.dumps({**TINY_LLAMA, "vocab_size": 128})
    (folder / "config.json").write_text(sizes)
    said = load(folder)
    assert "is not there" not in said and "shape" in said


@pytest.mark.parametrize("index", BROKEN)
def test_a_broken_index_hides_no_reason(folder, load, monkeypatch, index):
    monkeypatch.setattr(modalities, "_registered", [Tower])
    (folder / download.INDEX).write_text(index)
    assert load(folder) == "loaded"
    for name in SHARDS:
        (folder / name).unlink()
    assert "No safetensors found" in load(folder)


def test_a_shard_the_model_does_without_may_be_gone(folder, load):
    """One that held the tower alone, which somebody deleted for the space."""
    index = json.loads((folder / download.INDEX).read_text())["weight_map"]
    write_index(folder, {**index, "vision.x": "model-00003-of-00003.safetensors"})
    assert load(folder) == "loaded"
    shutil.rmtree(folder)

"""The version of a package's layout: beam loads what it reads right, and says
of the rest which version it met and which one it reads."""

import json

import pytest

from mlx_beam import cli, package
from mlx_beam._vendor.mlx_lm import utils
from tests.stub_tokenizer import StubTokenizer
from tests.test_quantized_kv import TINY_LLAMA
from tests.test_start_checks import AtTheWeights, free_port

# The newest version of the layout that beam reads, and one it does not know.
KNOWN, NEWER = 2, 3
NOTES = {
    "older_versions": {
        "compatible": "The KV cache default of this package is not applied.",
        "incompatible": "The weights use a format that older versions cannot read.",
    }
}


def packed(folder, **manifest):
    """A checkpoint in the package layout, its manifest as given beside a
    format and no parts."""
    (folder / "extras").mkdir()
    config = {**TINY_LLAMA, "extras": {"manifest": "extras/manifest.json"}}
    (folder / "config.json").write_text(json.dumps(config))
    whole = {"format": "beam", "parts": {}, **manifest}
    (folder / "extras" / "manifest.json").write_text(json.dumps(whole))
    return folder


@pytest.fixture
def start(monkeypatch, caplog):
    """`beam serve` on a folder: whether it came to the weights, and its log."""

    def weights(*args, **kwargs):
        raise AtTheWeights

    monkeypatch.setattr(utils, "load_tokenizer", lambda *a, **k: StubTokenizer())
    monkeypatch.setattr(utils, "load_model", weights)

    def run(folder):
        caplog.clear()
        with caplog.at_level("INFO"):
            try:
                code = cli.main(
                    ["serve", "--model", str(folder), "--port", free_port()]
                )
            except AtTheWeights:
                return True, caplog.text
        assert code == 3
        return False, caplog.text

    return run


def test_a_package_of_a_version_that_is_known_loads(tmp_path, start):
    loads, said = start(packed(tmp_path, version=KNOWN, compatible_from=KNOWN))
    assert loads and f"package: layout version {KNOWN}\n" in said


def test_a_newer_package_loads_from_the_version_it_names(tmp_path, start):
    loads, said = start(
        packed(tmp_path, version=NEWER, compatible_from=KNOWN, notes=NOTES)
    )
    assert loads
    assert f"layout version {NEWER}, read as version {KNOWN}" in said
    assert NOTES["older_versions"]["compatible"] in said
    assert NOTES["older_versions"]["incompatible"] not in said


def test_a_package_that_needs_a_newer_reader_stops_the_start(tmp_path, start):
    loads, said = start(
        packed(tmp_path, version=NEWER + 1, compatible_from=NEWER, notes=NOTES)
    )
    assert not loads
    assert f"layout version {NEWER + 1}" in said
    assert f"reads version {NEWER}; this one reads version {KNOWN}" in said
    assert NOTES["older_versions"]["incompatible"] in said
    assert NOTES["older_versions"]["compatible"] not in said


def test_a_package_older_than_every_known_version_stops_the_start(tmp_path, start):
    loads, said = start(packed(tmp_path, version=1))
    assert not loads
    assert "layout version 1" in said and f"none before version {KNOWN}" in said


@pytest.mark.parametrize(
    "manifest, said",
    [
        ({}, "names no version"),
        ({"version": "2"}, "names no version"),
        ({"version": True}, "names no version"),
        ({"version": KNOWN, "format": "other"}, "the format 'other'"),
        ({"version": NEWER}, f"reads version {NEWER}"),
        ({"version": NEWER, "compatible_from": "2"}, "compatible_from is '2'"),
        ({"version": NEWER, "compatible_from": -1}, "compatible_from is -1"),
        ({"version": KNOWN, "compatible_from": 2.0}, "compatible_from is 2.0"),
        ({"version": KNOWN, "compatible_from": NEWER}, "compatible_from is 3"),
    ],
)
def test_a_manifest_that_does_not_say_who_reads_it_is_refused(tmp_path, manifest, said):
    with pytest.raises(ValueError, match=said):
        package.read_manifest(packed(tmp_path, **manifest))


@pytest.mark.parametrize(
    "text, said",
    [
        ("{oops", "manifest.json is not JSON"),
        ("[" * 100_000, "manifest.json is not JSON"),
        ("[]", "manifest.json holds no JSON object"),
    ],
    ids=["broken", "deep", "list"],
)
def test_a_manifest_that_is_none_stops_the_start(tmp_path, start, text, said):
    folder = packed(tmp_path)
    (folder / "extras" / "manifest.json").write_text(text)
    loads, log = start(folder)
    assert not loads and said in log


@pytest.mark.parametrize(
    "name",
    [7, ["a"], "\x1b[31mred\nERROR forged", "x" * 100_000, "", False, "extras/"],
    ids=["number", "list", "control", "long", "empty", "false", "folder"],
)
def test_a_name_that_leads_to_no_manifest_stops_the_start(tmp_path, start, name):
    folder = packed(tmp_path)
    config = {**TINY_LLAMA, "extras": {"manifest": name}}
    (folder / "config.json").write_text(json.dumps(config))
    loads, said = start(folder)
    refusal = said.splitlines()[-1]
    assert not loads and "extras.manifest" in refusal
    assert refusal.isprintable() and len(refusal) < 2100


@pytest.mark.parametrize(
    "name", ["../auth.json", "extras/../../auth.json", "/auth.json"]
)
def test_a_manifest_lies_in_the_package(tmp_path, start, name):
    """Nothing of a file outside is shown."""
    outside = tmp_path / "auth.json"
    outside.write_text(json.dumps({"format": "SECRET"}))
    name = str(outside) if name.startswith("/") else name
    (tmp_path / "model").mkdir()
    folder = packed(tmp_path / "model", version=KNOWN)
    config = {**TINY_LLAMA, "extras": {"manifest": name}}
    (folder / "config.json").write_text(json.dumps(config))
    loads, said = start(folder)
    assert not loads and f"names a file outside the checkpoint, {name!r}" in said
    assert "SECRET" not in said


def test_a_snapshot_of_the_hub_is_links_to_outside(tmp_path, start):
    """Its files lie beside it, by their hash: the name alone counts."""
    blobs, snapshot = tmp_path / "blobs", tmp_path / "snapshots" / "abc"
    blobs.mkdir()
    snapshot.mkdir(parents=True)
    packed(snapshot, version=KNOWN)
    files = [snapshot / "config.json", snapshot / "extras/manifest.json"]
    for i, file in enumerate(files):
        (blobs / str(i)).write_bytes(file.read_bytes())
        file.unlink()
        file.symlink_to(blobs / str(i))
    loads, said = start(snapshot)
    assert loads and f"package: layout version {KNOWN}" in said


@pytest.mark.parametrize("text", ["{oops", "[]"])
def test_a_broken_config_is_named(tmp_path, start, text):
    """The manifest is looked for in it, before the model is built from it."""
    (tmp_path / "config.json").write_text(text)
    loads, said = start(tmp_path)
    assert not loads and "config.json" in said.splitlines()[-1]


def test_a_newer_layout_is_refused_for_its_version_not_for_its_shape(tmp_path):
    """A version that is not known may keep its parts elsewhere."""
    folder = packed(tmp_path, version=NEWER, compatible_from=NEWER, parts=None)
    with pytest.raises(ValueError, match="update mlx-beam"):
        package.read_manifest(folder)


@pytest.mark.parametrize(
    "notes",
    [None, [], {"older_versions": None}, {"older_versions": {"compatible": None}}],
)
def test_a_newer_package_without_a_note_loads_without_one(tmp_path, notes):
    folder = packed(tmp_path, version=NEWER, compatible_from=KNOWN, notes=notes)
    said = package.describe_version(package.read_manifest(folder))
    assert said == f"layout version {NEWER}, read as version {KNOWN}"


def test_a_note_cannot_write_into_the_log(tmp_path):
    """Someone else's text on its way to a terminal: no line of its own, no
    escape sequence, no reversed direction, and an end."""
    text = "one\n2026-12-24 ERROR two\x1b[31m\u202ethree " + "x" * 2000
    notes = {"older_versions": {"compatible": text}}
    folder = packed(tmp_path, version=NEWER, compatible_from=KNOWN, notes=notes)
    said = package.describe_version(package.read_manifest(folder))
    assert "one 2026-12-24 ERROR two [31m three xxx" in said
    assert said.isprintable() and len(said) < package.MAX_NOTE + 100


def test_a_checkpoint_without_a_manifest_loads(tmp_path, start):
    (tmp_path / "config.json").write_text(json.dumps(TINY_LLAMA))
    loads, said = start(tmp_path)
    assert loads and "package:" not in said
    assert package.read_manifest(tmp_path) is None

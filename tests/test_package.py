"""What a package says about who serves it, the version of its layout and that of
mlx-beam, and what it names as the better way. beam loads what it serves right, and
says of the rest which version it met and which one is needed."""

import json

import pytest

from mlx_beam import cli, families, package, server
from mlx_beam._vendor.mlx_lm import utils
from mlx_beam.choice import Choice, Choices
from mlx_beam.engine.kv import read_prefill
from tests.stub_tokenizer import StubTokenizer
from tests.test_quantized_kv import TINY_LLAMA, tiny_llama
from tests.test_start_checks import AtTheWeights, free_port

# The newest version of the layout that beam reads, and one it does not know.
KNOWN, NEWER = 2, 3
NOTE = "The weights use a format that older versions cannot read."


THIS = "0.2.0"
MANIFEST = "extras/manifest.json"
LIMITS = {"operations": 110, "elements": 120, "kv_bytes": 1 << 30}


@pytest.fixture(autouse=True)
def this_version(monkeypatch):
    """The tests name versions around it."""
    monkeypatch.setattr(package, "__version__", THIS)


def packed(folder, config=TINY_LLAMA, **manifest):
    """A checkpoint in the package layout, its manifest as given beside a
    format, a version that is known and no parts."""
    (folder / "extras").mkdir()
    config = {**config, "extras": {"manifest": "extras/manifest.json"}}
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

    def run(folder, *flags):
        caplog.clear()
        argv = ["serve", "--model", str(folder), "--port", free_port(), *flags]
        with caplog.at_level("INFO"):
            try:
                code = cli.main(argv)
            except AtTheWeights:
                return True, caplog.text
        assert code == 3
        return False, caplog.text

    return run


def not_used(folder):
    """What a start says it does without, when it makes no choice."""
    manifest = package.read_manifest(folder)
    return package.describe(manifest, package.choices(manifest))["not_used"]


OUTSIDE = [
    "../auth.json",
    "extras/../../auth.json",
    "extras/../auth.json",
    "folder/../auth.json",
    "/auth.json",
]


def beside_a_folder(tmp_path):
    """The place of a package that has a link to a folder beside it."""
    (tmp_path / "folder").mkdir()
    (tmp_path / "model").mkdir()
    (tmp_path / "model" / "folder").symlink_to(tmp_path / "folder")
    return tmp_path / "model"


def test_a_package_of_a_version_that_is_known_loads(tmp_path, start):
    loads, said = start(packed(tmp_path, version=KNOWN, compatible_from=KNOWN))
    assert loads and f"package: layout version {KNOWN}\n" in said
    assert "WARNING" not in said


def test_a_newer_package_loads_from_the_version_it_names(tmp_path, start):
    loads, said = start(
        packed(tmp_path, version=NEWER, compatible_from=KNOWN, mlx_beam={"note": NOTE})
    )
    assert loads
    assert f"layout version {NEWER}, read as version {KNOWN}" in said
    assert said.count("is built for a newer mlx-beam") == 1
    # On what is missing, and nothing says that anything is.
    assert NOTE not in said


def test_a_package_that_needs_a_newer_reader_stops_the_start(tmp_path, start):
    loads, said = start(
        packed(
            tmp_path, version=NEWER + 1, compatible_from=NEWER, mlx_beam={"note": NOTE}
        )
    )
    assert not loads
    assert f"layout version {NEWER + 1}" in said
    assert f"reads version {NEWER}; this one, {THIS}, reads version {KNOWN}" in said
    assert f'so update mlx-beam; the package says: "{NOTE}"' in said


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


@pytest.mark.parametrize("name", OUTSIDE)
def test_a_manifest_lies_in_the_package(tmp_path, start, name):
    """Nothing of a file outside is shown."""
    outside = tmp_path / "auth.json"
    outside.write_text(json.dumps({"format": "SECRET"}))
    name = str(outside) if name.startswith("/") else name
    folder = packed(beside_a_folder(tmp_path), version=KNOWN)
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
    names = ("mtp/head..v2.json", "extras/./mtp/head.json", "..head.json")
    parts = {str(i): {"file": name} for i, name in enumerate(names)}
    packed(snapshot, version=KNOWN, parts=parts)
    for i, file in enumerate([snapshot / "config.json", snapshot / MANIFEST]):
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


@pytest.mark.parametrize("name", OUTSIDE)
@pytest.mark.parametrize("where", ["kv_config", "mtp", "vision"])
def test_a_package_reads_no_file_outside_its_folder(tmp_path, start, where, name):
    """Whether or not this start uses the part, and nothing of the file is shown."""
    secret = tmp_path / "auth.json"
    secret.write_text(json.dumps([{"token": "SECRET"}]))
    name = str(secret) if name.startswith("/") else name
    parts = {where: {"file": name}}
    folder = packed(beside_a_folder(tmp_path), version=KNOWN, parts=parts)
    loads, said = start(folder)
    assert not loads and f"names a file outside the checkpoint, {name!r}" in said
    assert where in said and "SECRET" not in said


@pytest.mark.parametrize("name", ["", "extras/", None])
@pytest.mark.parametrize("where", ["kv_config", "mtp", "vision", "later"])
def test_a_part_that_names_no_file_stops_no_start(tmp_path, start, where, name):
    """It is missed by who reads the part."""
    folder = packed(tmp_path, version=KNOWN, parts={where: {"file": name}})
    loads, said = start(folder)
    assert loads, said


def test_a_newer_layout_is_refused_for_its_version_not_for_its_shape(tmp_path):
    """A version that is not known may keep its parts elsewhere."""
    folder = packed(tmp_path, version=NEWER, compatible_from=NEWER, parts=None)
    with pytest.raises(ValueError, match="update mlx-beam"):
        package.read_manifest(folder)


@pytest.mark.parametrize("where", ["runs_from", "full_from", "choice"])
def test_a_note_cannot_write_into_the_log(tmp_path, where):
    """Someone else's text on its way to a terminal: no line of its own, no
    escape sequence, no reversed direction, and an end."""
    text = "one\n2026-12-24 ERROR two\x1b[31m\u202ethree {{ 7 * 7 }} " + "x" * 5000
    block = {where: "0.3.0", "note": text}
    if where == "choice":
        block = {"choices": {text: 1}}
    folder = packed(tmp_path, version=KNOWN, mlx_beam=block)
    try:
        said = " ".join(not_used(folder))
    except ValueError as refusal:
        said = str(refusal)
    assert "one 2026-12-24 ERROR two [31m three {{ 7 * 7 }} xxx" in said
    assert said.isprintable() and len(said) < 2 * package.MAX_NOTE


@pytest.mark.parametrize("note", [None, "", 7, ["a"], " \n"])
def test_a_note_that_says_nothing_adds_nothing(tmp_path, note):
    block = {"full_from": "0.3.0", "note": note}
    [said] = not_used(packed(tmp_path, version=KNOWN, mlx_beam=block))
    assert said.endswith(f"and this is {THIS}")


def test_a_value_of_the_package_in_a_reason_has_an_end(tmp_path):
    block = {"choices": "x" * 100_000, "full_from": "y" * 100_000}
    folder = packed(tmp_path, version=KNOWN, mlx_beam=block)
    choices, full = not_used(folder)
    assert choices.endswith("no object") and full.endswith("no version of mlx-beam")
    assert len(choices) < 2100 and len(full) < 2100


def nested(depth):
    value = []
    for _ in range(depth):
        value = [value]
    return value


def test_a_value_too_deep_to_be_written_out_is_named_by_its_type(monkeypatch):
    """repr() of it overflows the stack. The choice is missed as any other."""
    deep = nested(50_000)
    manifest = {"version": KNOWN, "mlx_beam": {"choices": deep, "full_from": deep}}
    said = package.describe(manifest, package.choices(manifest))["not_used"]
    assert [text.count("of type list") for text in said] == [1, 1]
    choices = Choices()
    default = Choice("exact", "default")
    made = choices.make("prefill", default, package=deep, read=read_prefill)
    assert made == default and "of type list" in choices.missed[0]
    # Freed level by level: the interpreter would take the stack for it.
    while deep:
        deep = deep.pop()


def test_a_checkpoint_without_a_manifest_loads(tmp_path, start):
    (tmp_path / "config.json").write_text(json.dumps(TINY_LLAMA))
    loads, said = start(tmp_path)
    assert loads and "package:" not in said
    assert package.read_manifest(tmp_path) is None


# -- which mlx-beam a package needs -------------------------------------------


def test_a_package_that_runs_from_a_newer_mlx_beam_stops_the_start(tmp_path, start):
    block = {"runs_from": "0.3.0", "full_from": "0.4.0", "note": NOTE}
    loads, said = start(packed(tmp_path, version=KNOWN, mlx_beam=block))
    assert not loads
    assert f"runs from mlx-beam 0.3.0 on, and this is {THIS}; update mlx-beam;" in said
    assert f'the package says: "{NOTE}"' in said and "0.4.0" not in said


@pytest.mark.parametrize(
    "this, needed, serves",
    [
        ("0.2.0", "0.2.0", True),
        ("0.2.0", "0.1.0a13", True),
        ("0.10.0", "0.9.0", True),
        ("0.1.0a13", "0.1.0a14", False),
        # On its way to 0.1.0a14, it can have all that this one will have.
        ("0.1.0a14.dev28", "0.1.0a14", True),
        ("0.1.0a14.dev28+gabc1234", "0.1.0a14", True),
        ("0.1.0a14.dev28", "0.1.0a14.dev40", True),
        # An alpha is a release: a package it serves right names it.
        ("0.1.0a14", "0.1.0", False),
        ("0.2.0rc1", "0.2.0", False),
        ("0.2.0.post1", "0.2.0", True),
    ],
)
def test_a_development_build_counts_as_the_release_it_leads_to(
    tmp_path, start, monkeypatch, this, needed, serves
):
    monkeypatch.setattr(package, "__version__", this)
    block = {"runs_from": needed, "full_from": needed}
    loads, said = start(packed(tmp_path, version=KNOWN, mlx_beam=block))
    assert loads == serves and "WARNING" not in said
    assert ("update mlx-beam" in said) != serves


@pytest.mark.parametrize("this", ["0.1.1.dev30", "0.1.1.dev30+gabc", "0.0.0+unknown"])
def test_a_development_build_starts_and_warns_where_a_release_stops(
    tmp_path, start, monkeypatch, this
):
    """Its number leads to the next patch release, whatever it can do already."""
    block = {"runs_from": "0.2.0", "note": NOTE}
    folder = packed(tmp_path, version=KNOWN, mlx_beam=block)
    warning = f"runs from mlx-beam 0.2.0 on, and this is {this}, a development build"
    monkeypatch.setattr(package, "__version__", this)
    loads, said = start(folder)
    assert loads and said.count(warning) == 1
    assert said.count(f'needs; the package says: "{NOTE}"') == 1
    # Before the model is looked at: it can be what the build does not know.
    config = {"model_type": "of_tomorrow", "extras": {"manifest": MANIFEST}}
    (folder / "config.json").write_text(json.dumps(config))
    loads, said = start(folder)
    assert not loads and warning in said and "of_tomorrow" in said
    monkeypatch.setattr(package, "__version__", "0.1.1")
    loads, said = start(folder)
    assert not loads and "update mlx-beam" in said and "of_tomorrow" not in said


def test_a_package_that_beam_does_not_serve_in_full_says_from_when(tmp_path, start):
    block = {"runs_from": None, "full_from": "0.3.0", "note": "It drafts more."}
    loads, said = start(packed(tmp_path, version=KNOWN, mlx_beam=block))
    assert loads
    assert said.count("does all that the package names from 0.3.0 on") == 1
    assert f'and this is {THIS}; the package says: "It drafts more."' in said


@pytest.mark.parametrize(
    "block",
    [None, {}, {"runs_from": None, "full_from": None, "note": "Alone."}],
    ids=["null", "empty", "unknown"],
)
def test_a_package_that_does_not_know_who_serves_it_loads(tmp_path, start, block):
    loads, said = start(packed(tmp_path, version=KNOWN, mlx_beam=block))
    assert loads and "WARNING" not in said and "Alone" not in said


@pytest.mark.parametrize(
    "value", ["soon", "", 2, ["0.3.0"], True, "9" * 5000], ids=lambda v: repr(v)[:9]
)
def test_a_version_that_is_none_stops_the_start_only_where_it_must(
    tmp_path, start, value
):
    """Whether the package runs here is not known without the first; without the
    second only what it does here in full."""
    folder = packed(tmp_path, version=KNOWN, mlx_beam={"runs_from": value})
    loads, said = start(folder)
    assert not loads and "mlx_beam.runs_from is" in said
    manifest = {"format": "beam", "version": KNOWN, "parts": {}}
    manifest["mlx_beam"] = {"full_from": value}
    (folder / "extras" / "manifest.json").write_text(json.dumps(manifest))
    loads, said = start(folder)
    assert loads and "mlx_beam.full_from is" in said


@pytest.mark.parametrize("block", [[], "0.3.0", 0])
def test_a_block_that_is_no_object_stops_the_start(tmp_path, start, block):
    loads, said = start(packed(tmp_path, version=KNOWN, mlx_beam=block))
    assert not loads and "mlx_beam is no object" in said


def test_the_layout_comes_before_the_version_of_mlx_beam(tmp_path, start):
    """The block stands where an older mlx-beam finds it: the refusal names the
    release that reads the layout."""
    for block, release in (
        ({"runs_from": "0.3.0"}, " to 0.3.0 or newer"),
        ({"runs_from": "0.1.0"}, ""),
        ({"runs_from": "soon"}, ""),
        ([], ""),
    ):
        folder = tmp_path / str(release or block).replace("/", "")
        folder.mkdir()
        loads, said = start(
            packed(folder, version=NEWER, compatible_from=NEWER, mlx_beam=block)
        )
        assert not loads
        assert said.rstrip().endswith(f"so update mlx-beam{release}")


def test_the_version_of_mlx_beam_comes_before_the_model_and_the_flags(tmp_path, start):
    """An mlx-beam that is too old does not blame the model, which a newer one
    knows, or a flag."""
    folder = packed(
        tmp_path,
        {"model_type": "of_tomorrow"},
        version=KNOWN,
        mlx_beam={"runs_from": "0.3.0"},
    )
    for flags in ([], ["--exact-verify", "kernels", "--lookup"]):
        loads, said = start(folder, *flags)
        assert not loads and "runs from mlx-beam 0.3.0 on" in said
        assert "of_tomorrow" not in said


def test_the_version_of_mlx_beam_comes_before_the_parts(tmp_path, start):
    """A newer layout may keep its parts elsewhere."""
    block = {"runs_from": "0.3.0"}
    folder = packed(
        tmp_path, version=NEWER, compatible_from=KNOWN, parts=None, mlx_beam=block
    )
    loads, said = start(folder)
    assert not loads and "runs from mlx-beam 0.3.0 on" in said and "parts" not in said


UNKNOWN_MODEL = {"model_type": "of_tomorrow"}


@pytest.mark.parametrize(
    "config, flags, refusal",
    [
        (UNKNOWN_MODEL, [], "of_tomorrow not supported"),
        (TINY_LLAMA, ["--draft-model", "bundled"], "--draft-model bundled: "),
        (TINY_LLAMA, ["--kv-bits", "8", "--kv-group-size", "128"], "group size 128"),
    ],
    ids=["model", "head", "flag"],
)
@pytest.mark.parametrize(
    "layout, block, added",
    [
        (KNOWN, {"full_from": "0.3.0"}, "all that the package names from 0.3.0 on"),
        (NEWER, {}, "the package is built for a newer mlx-beam"),
        (NEWER, {"full_from": "0.3.0"}, "all that the package names from 0.3.0 on"),
    ],
    ids=["full_from", "layout", "both"],
)
def test_a_refusal_names_the_mlx_beam_that_may_do_without_it(
    tmp_path, start, config, flags, refusal, layout, block, added
):
    """The start stops before it comes to what is not used."""
    folder = packed(
        tmp_path,
        config,
        version=layout,
        compatible_from=KNOWN,
        mlx_beam={**block, "note": NOTE},
    )
    loads, said = start(folder, *flags)
    last = said.splitlines()[-1]
    assert not loads and refusal in last and added in last
    assert last.endswith(f'; the package says: "{NOTE}"')


def test_a_note_is_said_once_beside_both_versions(tmp_path, start, monkeypatch):
    monkeypatch.setattr(package, "__version__", "0.1.1.dev30")
    block = {"runs_from": "0.2.0", "full_from": "0.3.0", "note": NOTE}
    loads, said = start(packed(tmp_path, version=KNOWN, mlx_beam=block))
    assert loads and "from mlx-beam 0.2.0 on" in said and "from 0.3.0 on" in said
    assert said.count(NOTE) == 1


@pytest.mark.parametrize("at", ["load_tokenizer", "load_model"])
@pytest.mark.parametrize(
    "this, layout, block, added",
    [
        (THIS, NEWER, {}, "the package is built for a newer mlx-beam"),
        (THIS, KNOWN, {"full_from": "0.3.0"}, "that the package names from 0.3.0 on"),
        ("0.2.1.dev3", KNOWN, {"runs_from": "0.3.0"}, "runs from mlx-beam 0.3.0 on"),
    ],
    ids=["layout", "full_from", "runs_from"],
)
def test_a_refusal_names_it_wherever_the_start_stops(
    tmp_path, start, monkeypatch, at, this, layout, block, added
):
    """Weights in an unknown form show only when they are loaded."""

    def broken(*args, **kwargs):
        raise ValueError("Received 3 parameters not in model")

    monkeypatch.setattr(utils, at, broken)
    monkeypatch.setattr(package, "__version__", this)
    block = {**block, "note": NOTE}
    folder = packed(tmp_path, version=layout, compatible_from=KNOWN, mlx_beam=block)
    loads, said = start(folder)
    last = said.splitlines()[-1]
    assert not loads and "3 parameters not in model" in last
    assert last.count(added) == last.count(NOTE) == 1


def test_a_version_that_is_none_does_not_hide_the_refusal(tmp_path, start):
    block = {"full_from": "soon", "note": NOTE}
    folder = packed(tmp_path, UNKNOWN_MODEL, version=KNOWN, mlx_beam=block)
    loads, said = start(folder)
    assert not loads and said.rstrip().endswith("of_tomorrow not supported.")


@pytest.mark.parametrize("block", [None, {"full_from": "0.2.0", "note": NOTE}, {}])
def test_a_refusal_names_no_other_mlx_beam_where_none_would_do_more(
    tmp_path, start, block
):
    folder = packed(tmp_path, UNKNOWN_MODEL, version=KNOWN, mlx_beam=block)
    loads, said = start(folder)
    assert not loads and said.rstrip().endswith("of_tomorrow not supported.")


# -- what a package names as the better way -----------------------------------


@pytest.fixture
def health(monkeypatch, start, caplog):
    """A whole start with a tiny model: what /health shows, and the log."""

    def run(folder, *flags):
        served = []
        monkeypatch.setattr(utils, "load_model", lambda *a, **k: (tiny_llama(), {}))
        monkeypatch.setattr(server, "serve", lambda s, host, port: served.append(s))
        # The stub's template writes no text beside a call, and a start says so.
        caplog.set_level("ERROR", logger="mlx_beam.api.turns")
        caplog.clear()
        argv = ["serve", "--model", str(folder), "--port", free_port(), *flags]
        with caplog.at_level("INFO"):
            assert cli.main(argv) == 0
        return served[0].health(), caplog.text

    return run


def limits(health):
    told = health["batching"]["decode_buffer"]
    return [(told[n]["value"], told[n]["source"]) for n in sorted(told) if "MLX" in n]


def test_a_choice_of_the_package_is_in_use_and_named(tmp_path, health, monkeypatch):
    monkeypatch.delenv("MLX_MAX_OPS_PER_BUFFER", raising=False)
    monkeypatch.delenv("MLX_MAX_MB_PER_BUFFER", raising=False)
    block = {"choices": {"decode_buffer": LIMITS}}
    folder = packed(tmp_path, version=KNOWN, mlx_beam=block)
    shown, said = health(folder)
    assert limits(shown) == [(120, "manifest"), (110, "manifest")]
    assert shown["package"] == {"layout_version": KNOWN, "not_used": []}
    assert "'source': 'manifest'" in said and "WARNING" not in said
    monkeypatch.setenv("MLX_MAX_OPS_PER_BUFFER", "77")
    assert limits(health(folder)[0]) == [(120, "manifest"), (77, "environment")]


def test_a_choice_that_beam_cannot_follow_is_reported(tmp_path, health):
    """The start goes on with the best way there is; /health and the log say what
    the package named and why it is not in use."""
    named = {"decode_buffer": {**LIMITS, "operations": 0}, "way_of_tomorrow": "on"}
    block = {"choices": named, "full_from": "0.3.0"}
    folder = packed(tmp_path, version=KNOWN, mlx_beam=block)
    shown, said = health(folder)
    assert {source for _, source in limits(shown)} <= {"mlx", "environment"}
    buffer, unknown, full = shown["package"]["not_used"]
    assert buffer == "decode_buffer: operations must be a whole number from 1 on"
    assert unknown == f"choices: mlx-beam {THIS} does not know way_of_tomorrow"
    assert "from 0.3.0 on" in full
    for text in (buffer, unknown, full):
        assert said.count(f"package: {text}") == 1


def test_the_package_comes_before_the_family(tmp_path, health, monkeypatch):
    for name in ("MLX_MAX_OPS_PER_BUFFER", "MLX_MAX_MB_PER_BUFFER"):
        monkeypatch.delenv(name, raising=False)
    buffer = families.DecodeBuffer(operations=300, elements=310, kv_bytes=1 << 30)
    family = families.Family(decode_buffer=buffer)
    monkeypatch.setattr(families, "by_model_type", lambda kind: family)
    of_the_family = [(310, "model family"), (300, "model family")]
    for case, named, shown in (
        ("named", LIMITS, [(120, "manifest"), (110, "manifest")]),
        ("broken", {"operations": 1}, of_the_family),
        ("too large", {**LIMITS, "operations": 201}, of_the_family),
        ("null", None, of_the_family),
    ):
        (tmp_path / case).mkdir()
        block = {"choices": {"decode_buffer": named}}
        folder = packed(tmp_path / case, version=KNOWN, mlx_beam=block)
        assert limits(health(folder)[0]) == shown


def test_a_measured_prefill_that_beam_does_not_know_leaves_the_exact_one(
    tmp_path, health
):
    profile = tmp_path / "extras" / "kv_config.json"
    parts = {
        "kv_config": {
            "file": "extras/kv_config.json",
            "prefill": {"mode": "of_tomorrow"},
        }
    }
    folder = packed(tmp_path, version=KNOWN, parts=parts)
    profile.write_text('[{"layer_idx": 0, "bits": 8, "group_size": 32}]')
    shown, said = health(folder)
    policy = shown["kv"]["policy"]
    assert (policy["prefill"], policy["prefill_source"]) == ("exact", "default")
    [missed] = shown["package"]["not_used"]
    assert missed.startswith("parts.kv_config.prefill: ") and "of_tomorrow" in missed
    assert f"package: {missed}" in said


def test_a_plain_checkpoint_shows_no_package(tmp_path, health):
    (tmp_path / "config.json").write_text(json.dumps(TINY_LLAMA))
    shown, _ = health(tmp_path)
    assert shown["package"] is None

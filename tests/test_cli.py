import json
import logging
import os
import re
import socket
import stat
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from mlx_beam import __version__
from mlx_beam.cli import doctor, main

PEP440 = re.compile(
    r"^\d+(\.\d+)*((a|b|rc)\d+)?(\.post\d+)?(\.dev\d+)?(\+[0-9A-Za-z.]+)?$"
)


def test_version_is_pep440():
    assert PEP440.match(__version__), __version__


def test_version_flag(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0
    assert __version__ in capsys.readouterr().out


def test_doctor_json_has_the_fields(capsys):
    doctor(as_json=True)
    report = json.loads(capsys.readouterr().out)
    assert set(report) == {
        "mlx_beam",
        "python",
        "platform",
        "mlx",
        "device",
        "memory_gb",
        "ok",
        "error",
    }


def test_doctor_exit_code_follows_mlx(capsys):
    """Exit 0 iff mlx imports; on Apple silicon it must."""
    import platform

    try:
        import mlx.core  # noqa: F401

        has_mlx = True
    except ImportError:
        has_mlx = False
    rc = doctor(as_json=True)
    capsys.readouterr()
    assert rc == (0 if has_mlx else 1)
    if platform.system() == "Darwin" and platform.machine() == "arm64":
        assert has_mlx, "mlx must be installed on Apple silicon"


def test_doctor_keeps_the_load_error(monkeypatch, capsys):
    """An mlx that is installed but fails to load is reported with its error."""
    import builtins

    real_import = builtins.__import__

    def failing_import(name, *args, **kwargs):
        if name == "mlx.core":
            raise ImportError("dlopen: Metal not available")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", failing_import)
    rc = doctor(as_json=True)
    report = json.loads(capsys.readouterr().out)
    assert rc == 1 and report["ok"] is False
    assert (
        "failed to load" in report["error"] and "Metal not available" in report["error"]
    )


def test_doctor_reports_missing_package(monkeypatch, capsys):
    import builtins

    real_import = builtins.__import__

    def missing_import(name, *args, **kwargs):
        if name == "mlx.core":
            raise ModuleNotFoundError("No module named 'mlx'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", missing_import)
    rc = doctor(as_json=True)
    report = json.loads(capsys.readouterr().out)
    assert rc == 1 and "not installed" in report["error"]


def test_serve_kv_policy_from_arguments(tmp_path):
    from mlx_beam.cli import StartupError, kv_policy_from_args, main

    cfg = tmp_path / "kv.json"
    cfg.write_text('{"bits": 4, "group_size": 32, "layers": {"3": 8}}')
    import argparse

    args = argparse.Namespace(kv_bits=None, kv_group_size=None, kv_config=str(cfg))
    policy = kv_policy_from_args(args)
    assert (policy.bits, policy.group_size, policy.layers) == (4, 32, {3: 8})
    assert policy.bits_for(3) == 8 and policy.bits_for(0) == 4
    with pytest.raises(SystemExit):
        main(["serve", "--kv-bits", "3", "--model", "x"])
    # A package's list names the layers it quantizes; the rest follow --kv-bits.
    listed = tmp_path / "kv_config.json"
    listed.write_text(
        '[{"layer_idx": 3, "bits": 4, "group_size": 32}, {"layer_idx": 7, "bits": 4, "group_size": 32}]'
    )
    policy = kv_policy_from_args(
        argparse.Namespace(kv_bits=8, kv_group_size=None, kv_config=str(listed))
    )
    assert (policy.bits, policy.group_size, policy.layers) == (8, 32, {3: 4, 7: 4})
    assert policy.bits_for(7) == 4 and policy.bits_for(11) == 8
    policy = kv_policy_from_args(
        argparse.Namespace(kv_bits=None, kv_group_size=None, kv_config=str(listed))
    )
    assert policy.bits is None and policy.bits_for(11) is None
    mixed = tmp_path / "mixed.json"
    mixed.write_text(
        '[{"layer_idx": 3, "bits": 4, "group_size": 32}, {"layer_idx": 7, "bits": 4, "group_size": 64}]'
    )
    with pytest.raises(StartupError, match="one group size"):
        kv_policy_from_args(
            argparse.Namespace(kv_bits=8, kv_group_size=64, kv_config=str(mixed))
        )
    nameless = tmp_path / "nameless.json"
    nameless.write_text('[{"bits": 4}]')
    with pytest.raises(StartupError, match="layer_idx"):
        kv_policy_from_args(
            argparse.Namespace(kv_bits=8, kv_group_size=64, kv_config=str(nameless))
        )
    # Without bits an entry must be an error, not "this layer stays at model
    # precision" behind the caller's back (nor with an explicit null).
    for text in ('[{"layer_idx": 3}]', '[{"layer_idx": 3, "bits": null}]'):
        bitless = tmp_path / "bitless.json"
        bitless.write_text(text)
        with pytest.raises(StartupError, match="bits"):
            kv_policy_from_args(
                argparse.Namespace(kv_bits=8, kv_group_size=64, kv_config=str(bitless))
            )


def serve_args(*argv):
    import argparse

    from mlx_beam.cli import add_serve_arguments

    p = argparse.ArgumentParser()
    add_serve_arguments(p)
    return p.parse_args(["--model", "m", *argv])


def test_serve_flags_carry_mlx_lm_names_and_units():
    args = serve_args(
        "--model-alias",
        "alias",
        "--prompt-cache-bytes",
        "1073741824",
        "--max-completion-tokens",
        "64",
        "--decode-concurrency",
        "4",
        "--allowed-origins",
        "http://a",
        "http://b",
        "--chat-template-args",
        '{"enable_thinking": false}',
    )
    assert args.model_alias == "alias" and args.prompt_cache_bytes == 2**30
    assert args.max_completion_tokens == 64 and args.decode_concurrency == 4
    assert args.allowed_origins == ["http://a", "http://b"]
    assert args.chat_template_args == {"enable_thinking": False}
    assert serve_args().allowed_origins == [] and serve_args().temp is None
    assert serve_args().api_key is None and not serve_args().skip_api_key
    assert serve_args("--allowed-hosts", "mac.lan", "10.0.0.5").allowed_hosts == [
        "mac.lan",
        "10.0.0.5",
    ]
    with pytest.raises(SystemExit):
        serve_args("--chat-template-args", "[1]")
    with pytest.raises(SystemExit):
        serve_args("--served-name", "x")


def test_chat_template_flag_takes_text_or_a_file(tmp_path):
    from mlx_beam.cli import chat_template_from_args

    path = tmp_path / "t.jinja"
    path.write_text("{{ messages }}")
    assert chat_template_from_args(serve_args("--chat-template", str(path))) == (
        "{{ messages }}"
    )
    assert (
        chat_template_from_args(serve_args("--chat-template", "{{ x }}")) == "{{ x }}"
    )
    assert chat_template_from_args(serve_args()) is None
    # A real template is longer than a file name may be; still text.
    long_template = "{% for m in messages %}{{ m.content }}{% endfor %}" * 12
    assert (
        chat_template_from_args(serve_args("--chat-template", long_template))
        == long_template
    )


def test_bad_flags_fail_before_the_model_loads(tmp_path):
    import argparse

    from mlx_beam.cli import StartupError, kv_policy_from_args, main

    bad = tmp_path / "kv.json"
    bad.write_text('{"bits": 4, "layers": [1, 2]}')
    with pytest.raises(StartupError, match="kv-config"):
        kv_policy_from_args(
            argparse.Namespace(kv_bits=None, kv_group_size=64, kv_config=str(bad))
        )
    with pytest.raises(StartupError, match="kv-config"):
        kv_policy_from_args(
            argparse.Namespace(kv_bits=None, kv_group_size=64, kv_config="/nowhere")
        )
    with pytest.raises(SystemExit):
        main(["serve", "--model", "x", "--log-level", "LOUD"])
    with pytest.raises(SystemExit):
        main(["serve", "--model", "x", "--decode-share", "1.5"])
    assert serve_args("--log-level", "debug").log_level == "DEBUG"
    assert serve_args().max_completion_tokens is None


def test_kv_prefill_comes_from_the_flag_the_profile_or_the_default(tmp_path):
    from mlx_beam.cli import StartupError, kv_policy_from_args

    policy = kv_policy_from_args(serve_args("--kv-bits", "8"))
    assert (policy.prefill, policy.prefill_source) == ("exact", "default")
    # A package profile measured with the thrifty mode says so in its object form.
    profile = tmp_path / "kv.json"
    profile.write_text(
        '{"bits": 8, "group_size": 64, "layers": {}, "prefill": "quantized"}'
    )
    policy = kv_policy_from_args(serve_args("--kv-config", str(profile)))
    assert (policy.prefill, policy.prefill_source) == ("quantized", "profile")
    # The flag is the operator's word and beats the profile - visibly.
    policy = kv_policy_from_args(
        serve_args("--kv-config", str(profile), "--kv-prefill", "exact")
    )
    assert (policy.prefill, policy.prefill_source) == ("exact", "flag")
    # The package list carries no such field; the flag still applies.
    listed = tmp_path / "kv_config.json"
    listed.write_text('[{"layer_idx": 3, "bits": 4, "group_size": 64}]')
    policy = kv_policy_from_args(
        serve_args(
            "--kv-bits", "8", "--kv-config", str(listed), "--kv-prefill", "quantized"
        )
    )
    assert (policy.prefill, policy.prefill_source) == ("quantized", "flag")
    bad = tmp_path / "bad.json"
    bad.write_text('{"bits": 8, "prefill": "later"}')
    with pytest.raises(StartupError, match="prefill"):
        kv_policy_from_args(serve_args("--kv-config", str(bad)))


def test_kv_prefill_from_the_package_manifest_only_for_its_own_kv_config(tmp_path):
    """A package's manifest says which prefill mode its kv_config was measured
    with; that applies when the served profile is that file (by path or by
    hash), not to another profile and not over a flag or the file's own word."""
    import logging

    from mlx_beam.cli import kv_policy_from_args, policy_with_package_prefill
    from mlx_beam.package import sha256_of

    pkg = tmp_path / "pkg"
    (pkg / "extras").mkdir(parents=True)
    listed = pkg / "extras" / "kv_config.json"
    listed.write_text('[{"layer_idx": 3, "bits": 4, "group_size": 64}]')
    (pkg / "config.json").write_text(
        json.dumps(
            {"model_type": "llama", "extras": {"manifest": "extras/manifest.json"}}
        )
    )
    (pkg / "extras" / "manifest.json").write_text(
        json.dumps(
            {
                "format": "beam",
                "version": 1,
                "parts": {
                    "kv_config": {
                        "file": "extras/kv_config.json",
                        "sha256": sha256_of(listed),
                        "prefill": {"mode": "quantized", "measured": "2026-09-18"},
                    }
                },
            }
        )
    )
    log = logging.getLogger("beam-test")

    args = serve_args("--kv-bits", "8", "--kv-config", str(listed))
    policy = policy_with_package_prefill(kv_policy_from_args(args), args, pkg, log)
    assert (policy.prefill, policy.prefill_source) == ("quantized", "manifest")

    # The same bytes under another path are the same profile.
    copy = tmp_path / "elsewhere.json"
    copy.write_text(listed.read_text())
    args = serve_args("--kv-bits", "8", "--kv-config", str(copy))
    policy = policy_with_package_prefill(kv_policy_from_args(args), args, pkg, log)
    assert (policy.prefill, policy.prefill_source) == ("quantized", "manifest")

    # The package's file edited in place is not the measured profile: the
    # manifest carries a hash, and the hash decides, not the path.
    listed.write_text('[{"layer_idx": 3, "bits": 8, "group_size": 64}]')
    args = serve_args("--kv-bits", "8", "--kv-config", str(listed))
    policy = policy_with_package_prefill(kv_policy_from_args(args), args, pkg, log)
    assert (policy.prefill, policy.prefill_source) == ("exact", "default")
    listed.write_text('[{"layer_idx": 3, "bits": 4, "group_size": 64}]')

    # Another profile was not measured; the flag beats the manifest.
    other = tmp_path / "other.json"
    other.write_text('[{"layer_idx": 5, "bits": 8, "group_size": 64}]')
    args = serve_args("--kv-bits", "8", "--kv-config", str(other))
    policy = policy_with_package_prefill(kv_policy_from_args(args), args, pkg, log)
    assert (policy.prefill, policy.prefill_source) == ("exact", "default")
    args = serve_args("--kv-config", str(listed), "--kv-prefill", "exact")
    policy = policy_with_package_prefill(kv_policy_from_args(args), args, pkg, log)
    assert (policy.prefill, policy.prefill_source) == ("exact", "flag")

    # A plain checkpoint has no manifest; nothing changes.
    plain = tmp_path / "plain"
    plain.mkdir()
    (plain / "config.json").write_text('{"model_type": "llama"}')
    args = serve_args("--kv-config", str(listed))
    policy = policy_with_package_prefill(kv_policy_from_args(args), args, plain, log)
    assert (policy.prefill, policy.prefill_source) == ("exact", "default")


def test_package_files_names_what_the_default_download_misses(tmp_path):
    """A repo id downloads `model*.safetensors`; a package keeps its draft
    head and tower sidecars in subfolders the pattern never matches. The
    second pass asks for exactly those, and nothing already covered."""
    import json

    from mlx_beam._vendor.mlx_lm.utils import package_files

    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "mtp_file": "mtp/weights.safetensors",
                "extras": {"manifest": "extras/manifest.json"},
            }
        )
    )
    (tmp_path / "extras").mkdir()
    (tmp_path / "extras" / "manifest.json").write_text(
        json.dumps(
            {
                "parts": {
                    "mtp": {"file": "mtp/weights.safetensors"},
                    "vision": {"file": "optiq/optiq_vision.safetensors"},
                }
            }
        )
    )
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "weight_map": {
                    "a": "model-00001-of-00002.safetensors",
                    "b": "optiq/optiq_vision.safetensors",
                }
            }
        )
    )
    assert package_files(tmp_path) == [
        "mtp/weights.safetensors",
        "optiq/optiq_vision.safetensors",
    ]
    assert package_files(tmp_path / "nowhere") == []


def test_a_download_makes_a_second_pass_for_the_package_files(tmp_path, monkeypatch):
    import json

    from mlx_beam._vendor.mlx_lm import utils

    calls = []

    def fake(repo, revision=None, allow_patterns=None):
        calls.append((repo, revision, list(allow_patterns)))
        config = {"mtp_file": "mtp/weights.safetensors"}
        (tmp_path / "config.json").write_text(json.dumps(config))
        return str(tmp_path)

    monkeypatch.setattr(utils, "snapshot_download", fake)
    assert utils._download("org/model", revision="r1") == tmp_path
    assert calls == [
        ("org/model", "r1", utils.DEFAULT_ALLOW_PATTERNS),
        ("org/model", "r1", ["mtp/weights.safetensors"]),
    ]


def test_the_second_pass_asks_for_the_commit_of_the_first(tmp_path, monkeypatch):
    """The Hub cache names a snapshot folder after its commit: a branch that
    moves between the two passes cannot put the package files in another
    snapshot than the weights. A local folder is not downloaded."""
    import json

    from mlx_beam._vendor.mlx_lm import utils

    commit = "0123456789abcdef0123456789abcdef01234567"
    snapshot = tmp_path / "snapshots" / commit
    calls = []

    def fake(repo, revision=None, allow_patterns=None):
        calls.append((repo, revision, list(allow_patterns)))
        snapshot.mkdir(parents=True, exist_ok=True)
        config = {"mtp_file": "mtp/weights.safetensors"}
        (snapshot / "config.json").write_text(json.dumps(config))
        return str(snapshot)

    monkeypatch.setattr(utils, "snapshot_download", fake)
    assert utils._download("org/model", revision="main") == snapshot
    assert calls == [
        ("org/model", "main", utils.DEFAULT_ALLOW_PATTERNS),
        ("org/model", commit, ["mtp/weights.safetensors"]),
    ]
    assert utils._download(str(snapshot)) == snapshot
    assert len(calls) == 2


COMMIT = "0123456789abcdef0123456789abcdef01234567"
NAMED = ["mtp/weights.safetensors", "optiq/optiq_vision.safetensors"]


def named_checkpoint(folder, calls, present):
    """A stand-in for `snapshot_download` that fills `folder` with a
    checkpoint naming `NAMED`; of those, only `present` is in the folder."""

    def fake(repo, revision=None, allow_patterns=None):
        calls.append((repo, revision, list(allow_patterns)))
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "config.json").write_text(json.dumps({"mtp_file": NAMED[0]}))
        index = {"weight_map": {"a": "model.safetensors", "b": NAMED[1]}}
        (folder / "model.safetensors.index.json").write_text(json.dumps(index))
        for name in present:
            (folder / name).parent.mkdir(parents=True, exist_ok=True)
            (folder / name).write_bytes(b"x")
        return str(folder)

    return fake


def test_a_complete_snapshot_makes_no_second_pass(tmp_path, monkeypatch):
    """A file in the folder of a commit is the file of that commit."""
    from mlx_beam._vendor.mlx_lm import utils

    snapshot = tmp_path / "snapshots" / COMMIT
    calls = []
    fake = named_checkpoint(snapshot, calls, present=NAMED)
    monkeypatch.setattr(utils, "snapshot_download", fake)
    assert utils._download("org/model", revision="main") == snapshot
    assert calls == [("org/model", "main", utils.DEFAULT_ALLOW_PATTERNS)]


def test_a_missing_file_comes_from_the_commit_of_the_first_pass(tmp_path, monkeypatch):
    from mlx_beam._vendor.mlx_lm import utils

    snapshot = tmp_path / "snapshots" / COMMIT
    calls = []
    fake = named_checkpoint(snapshot, calls, present=NAMED[:1])
    monkeypatch.setattr(utils, "snapshot_download", fake)
    assert utils._download("org/model", revision="main") == snapshot
    assert calls == [
        ("org/model", "main", utils.DEFAULT_ALLOW_PATTERNS),
        ("org/model", COMMIT, NAMED[1:]),
    ]


@pytest.mark.parametrize(
    "parent, name", [("cache", COMMIT), ("snapshots", COMMIT + "0")]
)
def test_a_folder_not_named_after_a_commit_keeps_the_revision(
    tmp_path, monkeypatch, parent, name
):
    """Only the Hub cache's `snapshots/<40 hex>` names a commit. Elsewhere a
    file in the folder can be of another revision: all named files are asked."""
    from mlx_beam._vendor.mlx_lm import utils

    folder = tmp_path / parent / name
    calls = []
    fake = named_checkpoint(folder, calls, present=NAMED[:1])
    monkeypatch.setattr(utils, "snapshot_download", fake)
    assert utils._download("org/model", revision="main") == folder
    assert calls == [
        ("org/model", "main", utils.DEFAULT_ALLOW_PATTERNS),
        ("org/model", "main", NAMED),
    ]


def test_startup_checks_come_before_the_load(tmp_path, monkeypatch, caplog):
    """A typo in the template path, a draft flag that is not 'bundled', a
    default out of range, an occupied port: every one of them is exit 3
    before the model is loaded - and argparse's own refusals stay 2."""
    import socket

    from mlx_beam.cli import chat_template_from_args, main

    loaded = []
    import mlx_beam._vendor.mlx_lm.utils as utils

    monkeypatch.setattr(utils, "load", lambda *a, **k: loaded.append(1) or (None, None))
    # A file that is not there, named like one.
    args = serve_args("--chat-template", str(tmp_path / "missing.jinja"))
    with pytest.raises(Exception, match="no such file"):
        chat_template_from_args(args)
    assert chat_template_from_args(serve_args("--chat-template", "{{ messages }}"))
    assert main(["serve", "--model", "x", "--chat-template", "tmpl/none.jinja"]) == 3
    assert main(["serve", "--model", "x", "--draft-model", "other/repo"]) == 3
    assert main(["serve", "--model", "x", "--temp", "9"]) == 3
    more_prompts = ["--decode-concurrency", "1", "--prompt-concurrency", "2"]
    assert main(["serve", "--model", "x", *more_prompts]) == 3
    assert "--prompt-concurrency 2" in caplog.text
    assert "--decode-concurrency 1" in caplog.text
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as taken:
        taken.bind(("127.0.0.1", 0))
        taken.listen(1)
        port = taken.getsockname()[1]
        assert (
            main(["serve", "--model", "x", "--host", "127.0.0.1", "--port", str(port)])
            == 3
        )
    assert not loaded
    for bad in (
        ["--prefill-step-size", "0"],
        ["--prompt-concurrency", "0"],
        ["--max-context", "-1"],
    ):
        with pytest.raises(SystemExit) as exc:
            main(["serve", "--model", "x", *bad])
        assert exc.value.code == 2


@pytest.mark.parametrize(
    "flags, rows",
    [
        ([], None),
        (["--decode-concurrency", "8", "--prompt-concurrency", "2"], None),
        (["--decode-concurrency", "1"], (1, 1)),
        (["--prompt-concurrency", "12"], (12, 12)),
    ],
)
def test_the_start_logs_a_concurrency_other_than_the_default(
    flags, rows, tmp_path, monkeypatch, caplog
):
    import socket

    import mlx_beam._vendor.mlx_lm.utils as utils

    class Loading(Exception):
        """The start came as far as the weights."""

    def load(*args, **kwargs):
        raise Loading

    (tmp_path / "config.json").write_text('{"model_type": "llama"}')
    monkeypatch.setattr(utils, "load", load)
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as free:
        free.bind(("127.0.0.1", 0))
        port = str(free.getsockname()[1])
    with caplog.at_level("INFO"), pytest.raises(Loading):
        main(["serve", "--model", str(tmp_path), "--port", port, *flags])
    lines = [r.getMessage() for r in caplog.records if "batching:" in r.getMessage()]
    if rows is None:
        assert not lines
    else:
        assert lines == [
            f"batching: decode concurrency {rows[0]} (default 8), "
            f"prompt concurrency {rows[1]} (default 2)"
        ]


def test_a_default_budget_without_room_for_a_block_stops_the_start(
    tmp_path, monkeypatch, caplog
):
    """After the load, serve checks the default budget against the model:
    on Muse 2 is exit 3 with the reason in the log, 0 and 3 go on."""
    import socket

    import mlx_beam._vendor.mlx_lm.utils as utils
    from mlx_beam import modalities
    from tests.test_families import MUSE

    class Past(Exception):
        """The start went on beyond the checks of the request defaults."""

    def past(*a, **k):
        raise Past

    (tmp_path / "config.json").write_text('{"model_type": "llama"}')
    monkeypatch.setattr(utils, "load", lambda *a, **k: (None, MUSE))
    monkeypatch.setattr(modalities, "load_frontend", past)
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as free:
        free.bind(("127.0.0.1", 0))
        port = str(free.getsockname()[1])

    def start(budget):
        argv = ["serve", "--model", str(tmp_path), "--port", port]
        try:
            return main([*argv, "--max-reasoning-tokens", budget])
        except Past:
            return "past"

    assert start("2") == 3
    assert "request defaults: max_reasoning_tokens from flag is 2" in caplog.text
    assert start("0") == "past" and start("3") == "past"


def test_a_vocabulary_that_cannot_finish_a_character_stops_the_start(
    tmp_path, monkeypatch, caplog
):
    """A token that leaves a character open, and no token of one byte that
    continues it: a forced close could cut the character, so serve stops
    with exit 3 and the reason in the log."""
    import socket

    import mlx_beam._vendor.mlx_lm.utils as utils
    from mlx_beam import modalities
    from tests.test_api import EuroTokenizer

    class Past(Exception):
        """The start went on beyond the check of the vocabulary."""

    def past(*a, **k):
        raise Past

    whole = EuroTokenizer("bpe")
    cut = EuroTokenizer("bpe")
    cut.raw[43] = cut.raw[44] = b"\x82\xac"
    (tmp_path / "config.json").write_text('{"model_type": "llama"}')
    monkeypatch.setattr(modalities, "load_frontend", past)
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as free:
        free.bind(("127.0.0.1", 0))
        port = str(free.getsockname()[1])

    def start(tok):
        monkeypatch.setattr(utils, "load", lambda *a, **k: (None, tok))
        try:
            return main(["serve", "--model", str(tmp_path), "--port", port])
        except Past:
            return "past"

    assert start(cut) == 3
    assert "reasoning budget: no token of one continuation byte" in caplog.text
    assert start(whole) == "past"


def test_lookup_flags_build_the_proposer(tmp_path, monkeypatch, caplog):
    """--lookup alone drafts copies, beside --draft-model bundled it goes
    first; a match under two tokens or over sixteen and a cap over 32 are
    refused before the load, a cap of 0 by argparse, and a lookup flag
    without --lookup is a hint."""
    import logging

    import mlx_beam._vendor.mlx_lm.utils as utils
    from mlx_beam.cli import proposer_from_args
    from mlx_beam.engine.lookup import ChainedProposer, LookupProposer
    from tests.test_speculative import synthetic_head_checkpoint, tiny_qwen35

    model = tiny_qwen35()
    path = synthetic_head_checkpoint(tmp_path, model, "beam")
    log = logging.getLogger("beam-test")
    alone = proposer_from_args(
        serve_args("--lookup", "--min-lookup-match", "4"), model, path, log
    )
    assert isinstance(alone, LookupProposer)
    assert (alone.min_match, alone.depth) == (4, 16)
    both = proposer_from_args(
        serve_args("--lookup", "--draft-model", "bundled", "--max-lookup-tokens", "12"),
        model,
        path,
        log,
    )
    assert isinstance(both, ChainedProposer)
    assert both.first.depth == 12 and both.second.kind == "mtp"
    assert both.second.depth == 3
    widest = proposer_from_args(
        serve_args("--lookup", "--max-lookup-tokens", "32", "--min-lookup-match", "16"),
        model,
        path,
        log,
    )
    assert (widest.min_match, widest.depth) == (16, 32)
    with caplog.at_level(logging.INFO, logger="beam-test"):
        quiet = proposer_from_args(
            serve_args("--max-lookup-tokens", "8"), model, path, log
        )
    assert quiet is None and "no effect without --lookup" in caplog.text

    def no_load(*args, **kwargs):
        raise AssertionError("the model was loaded")

    monkeypatch.setattr(utils, "_download", no_load)
    monkeypatch.setattr(utils, "load", no_load)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = str(s.getsockname()[1])
    refused = ["serve", "--model", "x", "--host", "127.0.0.1", "--port", port]
    for flags in (
        ["--min-lookup-match", "1"],
        ["--min-lookup-match", "17"],
        ["--max-lookup-tokens", "33"],
    ):
        assert main([*refused, "--lookup", *flags]) == 3
    with pytest.raises(SystemExit) as exc:
        main(["serve", "--model", "x", "--max-lookup-tokens", "0"])
    assert exc.value.code == 2


def test_a_flag_beats_the_kv_config_file(tmp_path):
    """The help text says so: --kv-bits and --kv-group-size win over what
    the checkpoint's kv_config carries; only an unset flag takes the file's."""
    import argparse

    from mlx_beam.cli import kv_policy_from_args

    cfg = tmp_path / "kv.json"
    cfg.write_text('{"bits": 4, "group_size": 32, "layers": {"3": 8}}')
    policy = kv_policy_from_args(
        argparse.Namespace(kv_bits=8, kv_group_size=128, kv_config=str(cfg))
    )
    assert (policy.bits, policy.group_size) == (8, 128) and policy.bits_for(3) == 8
    listed = tmp_path / "kv_config.json"
    listed.write_text('[{"layer_idx": 3, "bits": 4, "group_size": 32}]')
    policy = kv_policy_from_args(
        argparse.Namespace(kv_bits=None, kv_group_size=128, kv_config=str(listed))
    )
    assert policy.group_size == 128 and policy.bits_for(3) == 4
    # Nothing set anywhere: 64.
    assert (
        kv_policy_from_args(
            argparse.Namespace(kv_bits=None, kv_group_size=None, kv_config=None)
        ).group_size
        == 64
    )


def test_serve_flags_prompt_cache_dir(tmp_path):
    from mlx_beam.cli import StartupError, prepare_prompt_cache_dir

    args = serve_args(
        "--prompt-cache-dir",
        str(tmp_path / "cache"),
        "--prompt-cache-save-seconds",
        "2.5",
        "--prompt-cache-disk-bytes",
        "1024",
    )
    assert args.prompt_cache_dir == str(tmp_path / "cache")
    assert (
        args.prompt_cache_save_seconds == 2.5 and args.prompt_cache_disk_bytes == 1024
    )
    plain = serve_args()
    assert plain.prompt_cache_dir is None and plain.prompt_cache_save_seconds == 8.0
    assert plain.prompt_cache_disk_bytes == 100 * 1024**3
    with pytest.raises(SystemExit):
        serve_args("--prompt-cache-disk-bytes", "0")
    with pytest.raises(SystemExit):
        serve_args("--prompt-cache-save-seconds", "-1")
    made = prepare_prompt_cache_dir(str(tmp_path / "cache" / "prompt"))
    assert made.is_dir() and stat.S_IMODE(made.stat().st_mode) == 0o700
    assert prepare_prompt_cache_dir(str(made)) == made
    shared = tmp_path / "shared"
    shared.mkdir()
    shared.chmod(0o755)
    with pytest.raises(StartupError, match="0700"):
        prepare_prompt_cache_dir(str(shared))
    a_file = tmp_path / "file"
    a_file.write_text("x")
    with pytest.raises(StartupError, match="not a directory"):
        prepare_prompt_cache_dir(str(a_file))
    root = Path(__file__).resolve().parent.parent
    check = subprocess.run(
        [sys.executable, str(root / "tools" / "gen_config_reference.py"), "--check"],
        capture_output=True,
        text=True,
    )
    assert check.returncode == 0, check.stdout + check.stderr


@pytest.mark.parametrize(
    "foreign",
    [
        "photos/",
        "notes.txt",
        "a" * 64,
        "budget.lock/",
        "a" * 65 + "/",
        "a" * 64 + "g/",
        "a" * 63 + "/",
        "g" * 64 + "/",
        "A" * 64 + "/",
        ".DS_Store/",
    ],
    ids=[
        "folder",
        "file",
        "file-named-as-a-namespace",
        "folder-named-as-the-lock",
        "folder-of-65-hex-characters",
        "folder-of-64-hex-characters-and-more",
        "folder-of-63-hex-characters",
        "folder-of-64-characters-not-hex",
        "folder-of-64-upper-case-hex-characters",
        "folder-named-as-the-finder-file",
    ],
)
def test_a_prompt_cache_dir_with_anything_else_in_it_stops_the_start(tmp_path, foreign):
    from mlx_beam.cli import StartupError, prepare_prompt_cache_dir

    cache = tmp_path / "cache"
    cache.mkdir(mode=0o700)
    (cache / "budget.lock").touch()
    namespace = cache / ("0" * 64)
    namespace.mkdir()
    (namespace / "lock").touch()
    # What the cache writes itself, a namespace with only its lock included.
    assert prepare_prompt_cache_dir(str(cache)) == cache
    if foreign.endswith("/"):
        if foreign == "budget.lock/":
            (cache / "budget.lock").unlink()
        (cache / foreign.rstrip("/")).mkdir()
    else:
        (cache / foreign).write_text("x")
    with pytest.raises(StartupError, match="did not write"):
        prepare_prompt_cache_dir(str(cache))


def private_cache(tmp_path):
    cache = tmp_path / "cache"
    cache.mkdir(mode=0o700)
    (cache / "budget.lock").touch()
    return cache


def test_the_finder_file_in_a_prompt_cache_dir_is_no_foreign_entry(tmp_path):
    """Finder writes `.DS_Store` into any folder it shows: the start goes on
    with it, and the sweep neither counts nor touches it."""
    from mlx_beam.cli import prepare_prompt_cache_dir
    from mlx_beam.engine import persist

    cache = private_cache(tmp_path)
    (cache / ".DS_Store").write_bytes(b"f" * 4096)
    assert prepare_prompt_cache_dir(str(cache)) == cache
    stale = cache / ("a" * 64)
    stale.mkdir()
    (stale / "0.1.safetensors").write_bytes(b"x" * 1024)
    report = persist.sweep(
        str(cache), "none", 1, persist.monotonic() + 5, logging.getLogger("test")
    )
    assert report.total_before == 1024 and report.evicted == 1
    assert not (stale / "0.1.safetensors").exists()
    assert (cache / ".DS_Store").read_bytes() == b"f" * 4096


def test_the_finder_file_in_a_namespace_folder_is_not_the_cache_s(tmp_path):
    """Finder leaves its file in a namespace folder it shows too: the sweep
    neither counts nor deletes it, and a folder with only its lock and that
    file is no namespace yet."""
    from mlx_beam.engine import persist

    cache = private_cache(tmp_path)
    shown = cache / ("b" * 64)
    shown.mkdir()
    (shown / "lock").touch()
    (shown / ".DS_Store").write_bytes(b"f" * 4096)
    stale = cache / ("a" * 64)
    stale.mkdir()
    (stale / "0.1.safetensors").write_bytes(b"x" * 1024)
    (stale / ".DS_Store").write_bytes(b"f" * 4096)
    report = persist.sweep(
        str(cache), "none", 1, persist.monotonic() + 5, logging.getLogger("test")
    )
    assert report.total_before == 1024
    # The stale one is gone; the one Finder showed is no namespace.
    assert report.evicted == 1 and report.other_namespaces == 0
    assert not (stale / "0.1.safetensors").exists()
    assert (stale / ".DS_Store").read_bytes() == b"f" * 4096
    assert (shown / ".DS_Store").read_bytes() == b"f" * 4096


@pytest.mark.parametrize(
    "entries, remove",
    [
        (["notes.txt"], True),
        (["notes.txt", "todo.txt"], False),
        (["notes/"], False),
        (["notes@file"], False),
        (["notes@folder"], False),
        (["notes@locked"], False),
    ],
    ids=[
        "one-file",
        "two-files",
        "one-folder",
        "a-link-to-a-file",
        "a-link-to-a-folder",
        "a-link-into-a-locked-folder",
    ],
)
def test_the_refusal_says_to_remove_one_foreign_file(tmp_path, entries, remove):
    """Only a regular file gets "remove it"; a link is never followed to
    find out what it points to."""
    from mlx_beam.cli import StartupError, prepare_prompt_cache_dir

    targets = tmp_path / "targets"
    (targets / "folder").mkdir(parents=True)
    (targets / "file").write_text("x")
    (targets / "locked").mkdir()
    (targets / "locked" / "file").write_text("x")
    cache = private_cache(tmp_path)
    for name in entries:
        if name.endswith("/"):
            (cache / name.rstrip("/")).mkdir()
        elif "@" in name:
            target = {"file": "file", "folder": "folder", "locked": "locked/file"}
            link, to = name.split("@")
            (cache / link).symlink_to(targets / target[to])
        else:
            (cache / name).write_text("x")
    (targets / "locked").chmod(0)
    try:
        with pytest.raises(StartupError) as refused:
            prepare_prompt_cache_dir(str(cache))
    finally:
        (targets / "locked").chmod(0o700)
    message = str(refused.value)
    assert f"'{entries[0].rstrip('/').split('@')[0]}'" in message
    assert ("remove it" in message) is remove
    assert ("holds an entry " in message) is (len(entries) == 1)
    assert "name a directory of its own" in message


@pytest.mark.parametrize("name", ["budget.lock", ".DS_Store"])
def test_a_link_named_as_a_file_the_cache_keeps_is_foreign(tmp_path, name):
    """The budget lock and the Finder file count only as regular files: a
    symlink with their name stops the start."""
    from mlx_beam.cli import StartupError, prepare_prompt_cache_dir

    outside = tmp_path / "outside.txt"
    outside.write_text("x")
    cache = tmp_path / "cache"
    cache.mkdir(mode=0o700)
    (cache / name).symlink_to(outside)
    with pytest.raises(StartupError, match="did not write"):
        prepare_prompt_cache_dir(str(cache))


def test_a_link_named_as_a_namespace_is_foreign_and_never_followed(tmp_path):
    """A symlink with a namespace's name stops the start; the sweep does not
    take it for a namespace, so nothing behind it is counted or deleted."""
    from mlx_beam.cli import StartupError, prepare_prompt_cache_dir
    from mlx_beam.engine import persist

    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "0.1.safetensors").write_bytes(b"x" * 4096)
    (outside / "manifest.json").write_text("{}")
    cache = private_cache(tmp_path)
    (cache / ("a" * 64)).symlink_to(outside, target_is_directory=True)
    with pytest.raises(StartupError, match="did not write"):
        prepare_prompt_cache_dir(str(cache))
    report = persist.sweep(
        str(cache), "none", 1, persist.monotonic() + 5, logging.getLogger("test")
    )
    assert report.total_before == 0 and report.evicted == 0
    assert (outside / "0.1.safetensors").read_bytes() == b"x" * 4096


def test_a_link_in_a_namespace_is_neither_counted_nor_followed(tmp_path):
    """The sweep that clears a namespace counts and removes its own files
    only; a symlink named as a data file leaves what it points to alone."""
    from mlx_beam.engine import persist

    outside = tmp_path / "outside.safetensors"
    outside.write_bytes(b"y" * 5000)
    cache = private_cache(tmp_path)
    stale = cache / ("a" * 64)
    stale.mkdir()
    (stale / "0.1.safetensors").write_bytes(b"x" * 1000)
    (stale / "1.1.safetensors").symlink_to(outside)
    report = persist.sweep(
        str(cache), "none", 1, persist.monotonic() + 5, logging.getLogger("test")
    )
    assert report.total_before == 1000
    assert report.evicted == 1 and report.evicted_bytes == 1000
    assert outside.read_bytes() == b"y" * 5000


def acl_entries(path):
    listing = subprocess.run(
        ["ls", "-led", str(path)], capture_output=True, text=True, check=True
    )
    return listing.stdout.splitlines()[1:]


INHERITED = (
    "group:everyone allow list,add_file,search,add_subdirectory,"
    "file_inherit,directory_inherit"
)


def started(path):
    """The cache folder a start takes, or the reason it refuses one."""
    from mlx_beam.cli import StartupError, prepare_prompt_cache_dir

    try:
        return prepare_prompt_cache_dir(str(path))
    except (StartupError, OSError) as refused:
        return refused


@pytest.mark.skipif(
    sys.platform != "darwin", reason="an ACL past the mode bits is macOS's"
)
def test_a_prompt_cache_dir_whose_acl_lets_others_in_stops_the_start(tmp_path):
    """Under a folder whose ACL its children inherit: a new cache folder is
    made without the inherited entries, an existing one with them stops the
    start, mode 0700 or not."""
    from mlx_beam.cli import StartupError, prepare_prompt_cache_dir

    shared = tmp_path / "shared"
    shared.mkdir()
    subprocess.run(["chmod", "+a", INHERITED, str(shared)], check=True)
    made = prepare_prompt_cache_dir(str(shared / "new"))
    assert acl_entries(made) == []
    old = shared / "old"
    old.mkdir()
    old.chmod(0o700)
    assert len(acl_entries(old)) == 1
    with pytest.raises(StartupError, match="ACL"):
        prepare_prompt_cache_dir(str(old))


def test_a_new_prompt_cache_dir_that_is_not_empty_stops_the_start(
    tmp_path, monkeypatch
):
    """What gets into a new cache folder before its ACL is gone - another
    user's folder under a namespace's name, say - stops the start."""
    from mlx_beam import cli
    from mlx_beam.engine import private_dir

    drop_acl = private_dir.drop_acl

    def planted(path):
        (path / ("b" * 64)).mkdir()
        drop_acl(path)

    monkeypatch.setattr(private_dir, "drop_acl", planted)
    with pytest.raises(cli.StartupError, match="not empty"):
        cli.prepare_prompt_cache_dir(str(tmp_path / "new"))
    # The refused folder never becomes the cache folder: the next start
    # makes a new one and finds nothing of it.
    assert not (tmp_path / "new").exists()
    monkeypatch.setattr(private_dir, "drop_acl", drop_acl)
    assert started(tmp_path / "new") == tmp_path / "new"
    assert list((tmp_path / "new").iterdir()) == []


@pytest.mark.skipif(
    sys.platform != "darwin", reason="an ACL past the mode bits is macOS's"
)
@pytest.mark.parametrize(
    "entry",
    ["user:{owner} allow list,search,add_file", "user:nobody deny add_file"],
    ids=["owner-only", "deny-only"],
)
def test_an_acl_that_lets_no_one_else_in_starts(tmp_path, entry):
    """The start takes the folder, and the cache can write its first file
    into it."""
    import pwd
    from time import monotonic

    from mlx_beam.engine import persist

    owner = pwd.getpwuid(os.getuid()).pw_name
    cache = tmp_path / "cache"
    cache.mkdir(mode=0o700)
    subprocess.run(["chmod", "+a", entry.format(owner=owner), str(cache)], check=True)
    assert len(acl_entries(cache)) == 1
    assert started(cache) == cache
    persist.sweep(str(cache), "a" * 64, 10**12, monotonic() + 5, logging.getLogger("t"))
    assert (cache / persist.BUDGET_LOCK).is_file()


class NoAclVolume:
    """libc on a file system without ACLs: each ACL call fails with ENOTSUP."""

    def _unsupported(self, *args):
        import ctypes
        import errno

        ctypes.set_errno(errno.ENOTSUP)
        return None

    acl_get_file = _unsupported

    def acl_set_file(self, *args):
        self._unsupported()
        return -1

    def acl_init(self, *args):
        return 1

    def acl_free(self, *args):
        return 0


def no_acl_support(monkeypatch):
    import errno

    from mlx_beam.engine import private_dir

    def unsupported(*args):
        raise OSError(errno.ENOTSUP, os.strerror(errno.ENOTSUP))

    monkeypatch.setattr(private_dir, "_libc", NoAclVolume)
    monkeypatch.setattr(os, "getxattr", unsupported, raising=False)
    monkeypatch.setattr(os, "removexattr", unsupported, raising=False)


def test_a_file_system_without_acls_starts_the_first_time(tmp_path, monkeypatch):
    """Without ACLs there is nothing to remove: the first start takes the
    new folder, and so does the next."""
    no_acl_support(monkeypatch)
    assert started(tmp_path / "new") == tmp_path / "new"
    assert started(tmp_path / "new") == tmp_path / "new"


@pytest.mark.parametrize("code", ["ENOTSUP", "EINVAL", "ENOSYS"])
def test_a_file_system_without_acls_or_an_exclusive_rename_starts_the_first_time(
    tmp_path, monkeypatch, code
):
    """As FAT and exFAT on macOS: no ACLs, and no rename that keeps a target. The
    first start makes the folder under its name with mode 0700, the next
    takes it, and nothing else stays in the parent."""
    import errno

    from mlx_beam.engine import private_dir

    def unsupported(*_):
        number = getattr(errno, code)
        raise OSError(number, os.strerror(number))

    no_acl_support(monkeypatch)
    monkeypatch.setattr(private_dir, "rename_exclusive", unsupported)
    cache = tmp_path / "cache"
    assert started(cache) == cache
    assert stat.S_IMODE(cache.stat().st_mode) == 0o700
    assert started(cache) == cache
    assert [f.name for f in tmp_path.iterdir()] == ["cache"]


def test_a_file_system_with_acls_and_no_exclusive_rename_says_to_make_it_by_hand(
    tmp_path, monkeypatch
):
    """With ACLs, a folder made under its name could be opened before its
    ACL is gone: without an exclusive rename the start says what to do."""
    import errno

    from mlx_beam.engine import private_dir

    def unsupported(*_):
        raise OSError(errno.ENOTSUP, os.strerror(errno.ENOTSUP))

    monkeypatch.setattr(private_dir, "rename_exclusive", unsupported)
    cache = tmp_path / "cache"
    assert f"make {cache} with mode 0700 by hand" in str(started(cache))
    assert list(tmp_path.iterdir()) == []


def test_a_file_system_that_gives_new_folders_an_open_mode_says_so(
    tmp_path, monkeypatch
):
    """As FAT or exFAT mounted with an open mask: no ACLs, and a new folder
    gets a mode that lets others in. The start names the file system, not an
    ACL, and leaves nothing in the parent."""
    from mlx_beam.engine import private_dir

    no_acl_support(monkeypatch)
    drop_acl = private_dir.drop_acl

    def open_mode(path):
        os.chmod(path, 0o755)
        return drop_acl(path)

    monkeypatch.setattr(private_dir, "drop_acl", open_mode)
    got = str(started(tmp_path / "cache"))
    assert "file system without ACLs" in got and "mode 0755" in got
    assert "ACL of" not in got
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("umask", [0o277, 0o477], ids=["no-write", "no-read"])
def test_a_new_cache_folder_gets_mode_0700_under_a_tight_umask(tmp_path, umask):
    """A umask that takes an owner's bit does not leave the cache a folder
    it cannot read or write, or the start a folder it cannot look into."""
    before = os.umask(umask)
    try:
        made = started(tmp_path / "cache")
    finally:
        os.umask(before)
    assert made == tmp_path / "cache"
    assert stat.S_IMODE(made.stat().st_mode) == 0o700
    assert [f.name for f in tmp_path.iterdir()] == ["cache"]


def posix_acl(*entries):
    """A POSIX ACL in its xattr form (<linux/posix_acl_xattr.h>): version 2,
    then (tag, permissions, id) per entry, little endian."""
    import struct

    return struct.pack("<I", 2) + b"".join(struct.pack("<HHI", *e) for e in entries)


# <linux/posix_acl.h>
USER_OBJ, USER, GROUP_OBJ, GROUP, MASK, OTHER = 0x01, 0x02, 0x04, 0x08, 0x10, 0x20
NO_ID = 0xFFFFFFFF


def default_acl(*named, group_class=0, other=0):
    """A default ACL with `named` entries, in the order the kernel checks."""
    base = [
        (USER_OBJ, 7, NO_ID),
        (GROUP_OBJ, group_class, NO_ID),
        (MASK, 7, NO_ID),
        (OTHER, other, NO_ID),
    ]
    return posix_acl(*sorted([*base, *named], key=lambda e: (e[0], e[2])))


@pytest.mark.parametrize("mask", [0, 4], ids=["empty mask", "read mask"])
def test_the_mask_of_a_default_acl_limits_its_entries(mask):
    """Named entries and the owning group get only what the mask lets
    through: an empty mask leaves no one else in."""
    from mlx_beam.engine.private_dir import posix_acl_grants

    acl = posix_acl(
        (USER_OBJ, 7, NO_ID),
        (USER, 7, os.getuid() + 1),
        (GROUP_OBJ, 7, NO_ID),
        (GROUP, 7, 20),
        (MASK, mask, NO_ID),
        (OTHER, 0, NO_ID),
    )
    assert posix_acl_grants(acl, os.getuid()) == (3 if mask else 0)


def test_a_default_acl_without_a_mask_gives_the_owning_group_its_entry():
    """A minimal ACL has no mask: the owning group gets what its entry
    holds."""
    from mlx_beam.engine.private_dir import posix_acl_grants

    acl = posix_acl((USER_OBJ, 7, NO_ID), (GROUP_OBJ, 5, NO_ID), (OTHER, 0, NO_ID))
    assert posix_acl_grants(acl, os.getuid()) == 1


def linux_xattrs(monkeypatch, xattrs: dict):
    """Linux on any host: the folders' extended attributes from `xattrs`."""
    import errno

    def get(path, name):
        try:
            return xattrs[(str(path), name)]
        except KeyError:
            raise OSError(errno.ENODATA, os.strerror(errno.ENODATA)) from None

    def remove(path, name):
        get(path, name)
        del xattrs[(str(path), name)]

    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(os, "getxattr", get, raising=False)
    monkeypatch.setattr(os, "removexattr", remove, raising=False)


@pytest.mark.parametrize(
    "named, classes, refused",
    [
        (((GROUP, 5, 20),), {}, True),
        (((USER, 7, os.getuid() + 1),), {}, True),
        (((GROUP, 7, os.getuid()),), {}, True),
        ((), {"group_class": 5}, True),
        ((), {"other": 4}, True),
        ((), {}, False),
    ],
    ids=[
        "a-group",
        "another-user",
        "a-group-with-the-owner-s-id",
        "the-group-class",
        "others",
        "none",
    ],
)
def test_a_default_acl_for_others_stops_the_start_on_linux(
    tmp_path, monkeypatch, named, classes, refused
):
    """On Linux the mode masks a folder's own ACL, but each folder and file
    made in it inherits its default ACL."""
    cache = tmp_path / "cache"
    cache.mkdir(mode=0o700)
    acl = default_acl(*named, **classes)
    linux_xattrs(monkeypatch, {(str(cache), "system.posix_acl_default"): acl})
    got = started(cache)
    assert (got != cache) is refused
    if refused:
        assert "setfacl -k" in str(got)


def test_a_default_acl_for_the_owner_alone_starts_on_linux(tmp_path, monkeypatch):
    cache = tmp_path / "cache"
    cache.mkdir(mode=0o700)
    owner = (USER, 7, os.getuid())
    linux_xattrs(
        monkeypatch, {(str(cache), "system.posix_acl_default"): default_acl(owner)}
    )
    assert started(cache) == cache


@pytest.mark.parametrize(
    "user, refused", [(0, False), (1, True)], ids=["the-owner", "another-user"]
)
def test_the_group_bits_of_an_acl_for_the_owner_alone_start_on_linux(
    tmp_path, monkeypatch, user, refused
):
    """On Linux the group bits of a folder with an ACL are its mask: they
    let no one in when the ACL names only the owner."""
    cache = tmp_path / "cache"
    cache.mkdir(mode=0o700)
    os.chmod(cache, 0o770)
    named = (USER, 7, os.getuid() + user)
    linux_xattrs(
        monkeypatch, {(str(cache), "system.posix_acl_access"): default_acl(named)}
    )
    got = started(cache)
    assert (got != cache) is refused
    if refused:
        assert "mode 0770 lets others in" in str(got)


@pytest.mark.parametrize("mode", [0o770, 0o750, 0o710])
def test_group_bits_without_an_acl_stop_the_start_on_linux(tmp_path, monkeypatch, mode):
    """Without an ACL the group bits are the group's own."""
    cache = tmp_path / "cache"
    cache.mkdir(mode=0o700)
    os.chmod(cache, mode)
    linux_xattrs(monkeypatch, {})
    assert f"mode {mode:04o} lets others in" in str(started(cache))


def test_group_bits_stop_the_start_on_the_host(tmp_path):
    cache = tmp_path / "cache"
    cache.mkdir(mode=0o700)
    os.chmod(cache, 0o750)
    assert "mode 0750 lets others in" in str(started(cache))


@pytest.mark.skipif(
    not sys.platform.startswith("linux"), reason="a POSIX access ACL is Linux's"
)
@pytest.mark.parametrize(
    "tag, refused", [(USER, False), (GROUP, True)], ids=["the-owner", "the-group"]
)
def test_an_access_acl_for_the_owner_alone_starts_on_linux(tmp_path, tag, refused):
    """On the host's own file system: the kernel shows the ACL's mask as the
    group bits, and an entry for the owner alone lets no one else in."""
    cache = tmp_path / "cache"
    cache.mkdir(mode=0o700)
    named = (tag, 7, os.getuid() if tag == USER else os.getgid())
    os.setxattr(cache, "system.posix_acl_access", default_acl(named))
    assert stat.S_IMODE(cache.stat().st_mode) == 0o770
    got = started(cache)
    assert (got != cache) is refused
    if refused:
        assert "mode 0770 lets others in" in str(got)


@pytest.mark.skipif(
    not sys.platform.startswith("linux"), reason="a POSIX default ACL is Linux's"
)
def test_a_new_cache_folder_drops_the_default_acl_it_inherits(tmp_path):
    """On the host's own file system: a new folder under a default ACL for a
    group is made without it, an existing one with it stops the start."""
    shared = tmp_path / "shared"
    shared.mkdir()
    group = default_acl((GROUP, 7, os.getgid()))
    os.setxattr(shared, "system.posix_acl_default", group)
    made = started(shared / "new")
    assert made == shared / "new"
    with pytest.raises(OSError):
        os.getxattr(made, "system.posix_acl_default")
    old = shared / "old"
    old.mkdir(mode=0o700)
    assert os.getxattr(old, "system.posix_acl_default") == group
    assert "setfacl -k" in str(started(old))
    from mlx_beam.engine import persist

    gone = shared / "gone"
    ns_dir = Path(persist.namespace_dir(str(gone), "a" * 64))
    for folder in (gone, ns_dir):
        with pytest.raises(OSError):
            os.getxattr(folder, "system.posix_acl_default")


@pytest.mark.skipif(sys.platform != "darwin", reason="the ACL is macOS's")
def test_an_acl_entry_for_another_user_stops_the_start(tmp_path):
    from mlx_beam.cli import StartupError

    cache = tmp_path / "cache"
    cache.mkdir(mode=0o700)
    subprocess.run(["chmod", "+a", "user:root allow list", str(cache)], check=True)
    got = started(cache)
    assert isinstance(got, StartupError) and "ACL" in str(got)


@pytest.mark.skipif(sys.platform != "darwin", reason="the ACL is macOS's")
def test_an_acl_entry_for_a_group_with_the_owner_s_number_stops_the_start(
    tmp_path, monkeypatch
):
    """A group whose number is the owner's uid is someone else."""
    from mlx_beam.cli import StartupError
    from mlx_beam.engine import private_dir

    libc = private_dir._libc()

    class OwnersNumberAsGroup:
        def __getattr__(self, name):
            return getattr(libc, name)

        @staticmethod
        def mbr_uuid_to_id(guid, found, kind):
            found._obj.value = os.getuid()
            kind._obj.value = 1  # ID_TYPE_GID in <membership.h>
            return 0

    monkeypatch.setattr(private_dir, "_libc", OwnersNumberAsGroup)
    cache = tmp_path / "cache"
    cache.mkdir(mode=0o700)
    subprocess.run(["chmod", "+a", "group:staff allow list", str(cache)], check=True)
    got = started(cache)
    assert isinstance(got, StartupError) and "ACL" in str(got)


@pytest.mark.skipif(sys.platform != "darwin", reason="the ACL is macOS's")
def test_an_acl_entry_whose_guid_maps_to_no_account_stops_the_start(
    tmp_path, monkeypatch
):
    """A GUID that maps to no account is someone else."""
    import errno

    from mlx_beam.cli import StartupError
    from mlx_beam.engine import private_dir

    libc = private_dir._libc()

    class NoAccount:
        def __getattr__(self, name):
            return getattr(libc, name)

        @staticmethod
        def mbr_uuid_to_id(guid, found, kind):
            return errno.ENOENT

    monkeypatch.setattr(private_dir, "_libc", NoAccount)
    cache = tmp_path / "cache"
    cache.mkdir(mode=0o700)
    subprocess.run(["chmod", "+a", "user:root allow list", str(cache)], check=True)
    got = started(cache)
    assert isinstance(got, StartupError) and "ACL" in str(got)


@pytest.mark.parametrize("left", [False, True], ids=["removed", "left"])
def test_a_new_cache_folder_that_cannot_take_its_name_says_what_to_do(
    tmp_path, monkeypatch, left
):
    """A parent that lets the account make a folder but not rename it: the
    start says to make the folder by hand, and names one it could not
    remove."""
    import errno

    from mlx_beam.cli import StartupError, prepare_prompt_cache_dir
    from mlx_beam.engine import private_dir

    def refuse(*_):
        raise PermissionError(errno.EACCES, os.strerror(errno.EACCES))

    monkeypatch.setattr(private_dir, "rename_exclusive", refuse)
    if left:
        monkeypatch.setattr(Path, "rmdir", refuse)
    cache = tmp_path / "cache"
    with pytest.raises(StartupError, match="--prompt-cache-dir") as refused:
        prepare_prompt_cache_dir(str(cache))
    message = str(refused.value)
    assert f"make {cache} with mode 0700 by hand" in message
    stray = list(tmp_path.iterdir())
    assert len(stray) == left and all(str(f) in message for f in stray)


def test_a_new_cache_folder_that_others_opened_is_never_used(tmp_path, monkeypatch):
    """On a file system with ACLs: a folder whose mode others changed
    before its ACL went is not private. It never takes the name, and the
    start names the ACL of the parent, not the file system."""
    from mlx_beam.engine import private_dir

    drop_acl = private_dir.drop_acl

    def opened(path):
        os.chmod(path, 0o777)
        drop_acl(path)
        return True

    monkeypatch.setattr(private_dir, "drop_acl", opened)
    cache = tmp_path / "cache"
    got = started(cache)
    assert got != cache and not cache.exists()
    assert "an ACL of" in str(got) and "file system without ACLs" not in str(got)


@pytest.mark.parametrize("way", ["lock", "save", "load"])
def test_a_cache_folder_gone_in_operation_is_made_again_private(tmp_path, way):
    """A save or load after the cache folder went makes it again as the
    start does: mode 0700, without the entries it would inherit."""
    from mlx_beam.engine import persist
    from mlx_beam.engine.prefix import PrefixStore

    shared = tmp_path / "shared"
    shared.mkdir()
    if sys.platform == "darwin":
        subprocess.run(["chmod", "+a", INHERITED, str(shared)], check=True)
    cache = shared / "cache"
    ns, log = "a" * 64, logging.getLogger("test")
    if way == "lock":
        persist.unlock_namespace(persist.lock_namespace(str(cache), ns))
    elif way == "save":
        persist.save_store(PrefixStore(), str(cache), ns, {}, 1.0, 10**12, log)
    else:
        persist.load_store(PrefixStore(), str(cache), ns, {}, "m", None, log)
    assert stat.S_IMODE(cache.stat().st_mode) == 0o700
    assert stat.S_IMODE((cache / ("a" * 64)).stat().st_mode) == 0o700
    if sys.platform == "darwin":
        assert acl_entries(cache) == [] and acl_entries(cache / ("a" * 64)) == []


def test_a_cache_folder_another_process_made_in_operation_is_used(
    tmp_path, monkeypatch
):
    """Two processes that make the cache folder again at the same time: the
    one that cannot take the name uses the folder the other made."""
    from mlx_beam.engine import persist, private_dir

    cache, drop_acl = tmp_path / "cache", private_dir.drop_acl

    def raced(path):
        carries = drop_acl(path)
        cache.mkdir(0o700)
        (cache / ("b" * 64)).mkdir(0o700)
        return carries

    monkeypatch.setattr(private_dir, "drop_acl", raced)
    assert persist.namespace_dir(str(cache), "a" * 64) == str(cache / ("a" * 64))
    assert sorted(f.name for f in cache.iterdir()) == ["a" * 64, "b" * 64]
    assert [f.name for f in tmp_path.iterdir()] == ["cache"]


@pytest.mark.parametrize("way", ["start", "operation"])
def test_a_cache_folder_another_process_made_open_meanwhile_is_refused(
    tmp_path, monkeypatch, way
):
    """The folder another process made while this one made it is held to
    what the start requires: one that lets others in is not used."""
    from mlx_beam.cli import StartupError
    from mlx_beam.engine import persist, private_dir

    cache, drop_acl = tmp_path / "cache", private_dir.drop_acl

    def raced(path):
        carries = drop_acl(path)
        cache.mkdir(0o755)
        os.chmod(cache, 0o755)
        return carries

    monkeypatch.setattr(private_dir, "drop_acl", raced)
    if way == "start":
        got = started(cache)
        assert isinstance(got, StartupError)
        assert "mode 0755 lets others in" in str(got)
    else:
        with pytest.raises(private_dir.NotPrivate, match="mode 0755 lets others in"):
            persist.namespace_dir(str(cache), "a" * 64)
    assert list(cache.iterdir()) == []


@pytest.mark.parametrize("way", ["start", "operation"])
def test_an_empty_cache_folder_another_process_made_meanwhile_is_kept(
    tmp_path, monkeypatch, way
):
    """Another process takes the name while this one makes its folder, and
    its folder is still empty: this one does not put its own in its place,
    it uses the one that is there."""
    from mlx_beam.cli import prepare_prompt_cache_dir
    from mlx_beam.engine import persist, private_dir

    cache, drop_acl, made = tmp_path / "cache", private_dir.drop_acl, []

    def raced(path):
        drop_acl(path)
        cache.mkdir(0o700)
        made.append(cache.stat().st_ino)

    monkeypatch.setattr(private_dir, "drop_acl", raced)
    if way == "start":
        assert prepare_prompt_cache_dir(str(cache)) == cache
    else:
        ns_dir = persist.namespace_dir(str(cache), "a" * 64)
        assert ns_dir == str(cache / ("a" * 64))
    assert cache.stat().st_ino == made[0]
    assert [f.name for f in tmp_path.iterdir()] == ["cache"]


@pytest.mark.parametrize("way", ["start", "operation"])
def test_a_cache_folder_put_in_place_of_the_new_one_after_its_check_is_refused(
    tmp_path, monkeypatch, way
):
    """Another account that can rename entries in the parent puts its own
    folder in place of the new one between the check and the rename: the
    folder that took the name is held to what the start requires."""
    from mlx_beam.cli import StartupError
    from mlx_beam.engine import persist, private_dir

    cache, rename_exclusive = tmp_path / "cache", private_dir.rename_exclusive

    def swapped(source, target):
        source.rmdir()
        source.mkdir(0o755)
        os.chmod(source, 0o755)
        rename_exclusive(source, target)

    monkeypatch.setattr(private_dir, "rename_exclusive", swapped)
    if way == "start":
        got = started(cache)
        assert isinstance(got, StartupError)
        assert "mode 0755 lets others in" in str(got)
    else:
        with pytest.raises(private_dir.NotPrivate, match="mode 0755 lets others in"):
            persist.namespace_dir(str(cache), "a" * 64)
    assert list(cache.iterdir()) == []


def test_a_new_cache_folder_whose_acl_cannot_go_is_removed(tmp_path, monkeypatch):
    """An inherited ACL that cannot be dropped stops the start with the
    reason, and the folder made for the name does not stay."""
    import errno

    from mlx_beam.cli import StartupError, prepare_prompt_cache_dir
    from mlx_beam.engine import private_dir

    def refuse(_):
        raise PermissionError(errno.EPERM, os.strerror(errno.EPERM))

    monkeypatch.setattr(private_dir, "drop_acl", refuse)
    cache = tmp_path / "cache"
    with pytest.raises(StartupError, match="--prompt-cache-dir") as refused:
        prepare_prompt_cache_dir(str(cache))
    assert f"make {cache} with mode 0700 by hand" in str(refused.value)
    assert list(tmp_path.iterdir()) == []


def test_a_new_cache_folder_of_another_account_is_never_used(tmp_path, monkeypatch):
    """A folder that another account put in place of the new one before the
    check is refused, even with mode 0700."""
    from mlx_beam.engine import private_dir

    me = os.getuid()
    monkeypatch.setattr(private_dir.os, "getuid", lambda: me + 1)
    with pytest.raises(private_dir.NotPrivate) as refused:
        private_dir.make_private_dir(tmp_path / "cache")
    assert not (tmp_path / "cache").exists()
    message = str(refused.value)
    assert f"owned by uid {me}" in message and f"runs as uid {me + 1}" in message
    assert "ACL" not in message


def test_a_cache_folder_of_another_account_stops_the_start(tmp_path, monkeypatch):
    """A folder there with mode 0700 is not private when another account
    owns it."""
    from mlx_beam.engine import private_dir

    cache = tmp_path / "cache"
    cache.mkdir(mode=0o700)
    me = os.getuid()
    monkeypatch.setattr(private_dir.os, "getuid", lambda: me + 1)
    assert f"owned by uid {me}, the server runs as uid {me + 1}" in str(started(cache))


def test_a_cache_folder_of_another_account_in_operation_is_refused(
    tmp_path, monkeypatch
):
    """The folder that took the name in operation is checked as one that
    exists: another account's is refused."""
    from mlx_beam.engine import persist, private_dir

    cache, rename_exclusive, me = (
        tmp_path / "cache",
        private_dir.rename_exclusive,
        os.getuid(),
    )

    def swapped(source, target):
        rename_exclusive(source, target)
        monkeypatch.setattr(private_dir.os, "getuid", lambda: me + 1)

    monkeypatch.setattr(private_dir, "rename_exclusive", swapped)
    with pytest.raises(private_dir.NotPrivate, match=f"owned by uid {me}"):
        persist.namespace_dir(str(cache), "a" * 64)


def test_the_namespace_names_the_vendored_mlx_lm_commit(tmp_path, monkeypatch):
    # A checkout that moves over a new pin keeps its engine version until it
    # is installed again; the model code that wrote the states is another.
    from mlx_beam._vendor import mlx_lm as vendored
    from mlx_beam.cli import cache_identity
    from mlx_beam.engine import KVPolicy, persist

    (tmp_path / "config.json").write_text('{"model_type": "x"}')

    def ns():
        identity = cache_identity(tmp_path, None, None)
        return persist.namespace(persist.namespace_parts(identity, KVPolicy(), []))

    first = ns()
    monkeypatch.setattr(vendored, "UPSTREAM_COMMIT", "0" * 40)
    assert ns() != first


def test_the_model_identity_covers_shards_in_subfolders(tmp_path):
    """A tower shard in a subfolder, named by the index: rewriting it alone
    changes the model part of the identity, and with it the namespace."""
    from mlx_beam.cli import cache_identity
    from mlx_beam.engine import KVPolicy, persist

    model = tmp_path / "model"
    (model / "vision").mkdir(parents=True)
    (model / "config.json").write_text('{"model_type": "x"}')
    (model / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "weight_map": {
                    "a": "model-00001.safetensors",
                    "v": "vision/model.safetensors",
                }
            }
        )
    )
    (model / "model-00001.safetensors").write_bytes(bytes(100))
    (model / "vision" / "model.safetensors").write_bytes(bytes(50))
    first = cache_identity(model, None, None)
    assert cache_identity(model, None, None) == first
    (model / "vision" / "model.safetensors").write_bytes(bytes(60))
    changed = cache_identity(model, None, None)
    assert changed["model"] != first["model"]

    def ns(identity):
        return persist.namespace(persist.namespace_parts(identity, KVPolicy(), []))

    assert ns(changed) != ns(first)
    assert [w[:2] for w in first["model"]["weights"]] == [
        ["model-00001.safetensors", 100],
        ["vision/model.safetensors", 50],
    ]
    assert first["model"]["config"] and first["model"]["index"]
    assert first["model"]["snapshot"] is None and first["model"]["kv_config"] is None
    assert first["vision"] is None and first["head_digest"] is None
    assert first["engine"] and first["mlx"]


@pytest.mark.parametrize("layout", ["beam", "shards"])
def test_the_head_digest_follows_the_files_without_reading_them(
    tmp_path, layout, monkeypatch
):
    """With a directory the identity names the draft head's files by path,
    size and mtime, as it names the weights, plus the manifest's SHA-256
    when it has one: a touch on a head file changes the digest, and nothing
    hashes the file for it."""
    import mlx_beam.package as package
    from mlx_beam.cli import cache_identity
    from mlx_beam.engine.proposer import load_bundled_head
    from tests.test_speculative import synthetic_head_checkpoint, tiny_qwen35

    model = tiny_qwen35()
    path = synthetic_head_checkpoint(tmp_path, model, layout)
    _, info = load_bundled_head(model, path)
    proposer = SimpleNamespace(describe=lambda: info)
    hashed = []
    original = package.sha256_of

    def counting(file):
        hashed.append(Path(file).name)
        return original(file)

    monkeypatch.setattr(package, "sha256_of", counting)
    first = cache_identity(path, None, proposer)
    assert first["head_digest"]
    head_file = path / info["files"][0]
    assert head_file.name not in hashed
    st = head_file.stat()
    os.utime(head_file, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000_000))
    second = cache_identity(path, None, proposer)
    assert second["head_digest"] != first["head_digest"]


def test_the_vision_identity_names_the_towers_pin(monkeypatch, tmp_path):
    """The package version of an editable checkout stays when the vendored
    tower code moves; an image entry must not outlive that move."""
    import tests
    from mlx_beam.cli import cache_identity

    monkeypatch.setattr(tests, "__version__", "0.1", raising=False)

    class Frontend:
        processor = SimpleNamespace(image_processor=SimpleNamespace(to_dict=dict))
        renderer = None

        def __init__(self, commit):
            self.commit = commit

        def describe(self):
            return {"provider": "stub", "vendored": {"mlx_vlm": self.commit}}

    (tmp_path / "config.json").write_text("{}")
    old = cache_identity(tmp_path, Frontend("a" * 40), None)["vision"]
    new = cache_identity(tmp_path, Frontend("b" * 40), None)["vision"]
    assert old["vendored"] == {"mlx_vlm": "a" * 40}
    assert {k for k in old if old[k] != new[k]} == {"vendored"}


def test_the_vision_identity_names_what_the_prefill_did_with_an_image(
    monkeypatch, tmp_path
):
    """An editable checkout keeps its version over a fix of the image mask:
    the states another mask wrote are not read."""
    import tests
    from mlx_beam.cli import cache_identity

    monkeypatch.setattr(tests, "__version__", "0.1", raising=False)

    class Frontend:
        def __init__(self, *needs):
            self.needs = needs
            self.processor = SimpleNamespace(
                image_processor=SimpleNamespace(to_dict=dict)
            )

        def describe(self):
            return {"provider": "stub"}

    (tmp_path / "config.json").write_text("{}")
    old = cache_identity(tmp_path, Frontend("input_embeddings"), None)["vision"]
    blocks = Frontend("input_embeddings", "block_mask")
    new = cache_identity(tmp_path, blocks, None)["vision"]
    assert {k for k in old if old[k] != new[k]} == {"needs"}


def test_the_vision_identity_names_the_processor_settings(monkeypatch, tmp_path):
    """The identity of an image entry carries the libraries that compute
    the features and a digest of the processor's effective settings."""
    import tests
    from mlx_beam.cli import cache_identity

    monkeypatch.setattr(tests, "__version__", "0.1", raising=False)

    class Frontend:
        def __init__(self, settings):
            self.processor = SimpleNamespace(
                image_processor=SimpleNamespace(to_dict=lambda: settings)
            )
            self.renderer = None

        def describe(self):
            return {
                "provider": "stub",
                "family": "f",
                "processor": {"source": "checkpoint", "class": "P"},
            }

    (tmp_path / "config.json").write_text("{}")
    first = cache_identity(tmp_path, Frontend({"size": 224, "mean": [0.5]}), None)
    vision = first["vision"]
    assert set(vision["libraries"]) == {
        "transformers",
        "torch",
        "torchvision",
        "pillow",
        "mistral-common",
    }
    assert all(v is None or isinstance(v, str) for v in vision["libraries"].values())
    assert vision["package"] == "0.1"
    assert isinstance(vision["settings"], str) and len(vision["settings"]) == 64
    assert vision["provider"] == "stub" and vision["family"] == "f"
    assert vision["preprocessor_config"] is None and vision["processor_config"] is None
    other = cache_identity(tmp_path, Frontend({"size": 256, "mean": [0.5]}), None)
    assert other["vision"]["settings"] != vision["settings"]
    assert other["model"] == first["model"]

"""The package layout as the engine reads it: config.json names the manifest
(`extras.manifest`), the manifest names the parts (`parts.<name>` with a
file, a SHA-256 and what the part carries). A checkpoint without the key is
a plain MLX checkpoint and every reader falls back to its own defaults.

Two fields say who reads a package right: `version`, the definition it was
built by, and `compatible_from`, the oldest version a reader has to know for
it. Each version is fixed, a field more is a new one.
"""

from __future__ import annotations

import hashlib
import json
from os.path import isfile
from pathlib import Path, PurePosixPath
from posixpath import normpath
from typing import Any

from mlx_beam.foreign_text import one_line

FORMAT = "beam"
# The versions of the layout that are read here, oldest first.
VERSIONS = (2,)
GENERATION_CONFIG = "generation_config.json"
# Characters of a package's own note in the log (placeholder).
MAX_NOTE = 500


def read_object(file: Path) -> dict[str, Any]:
    """The JSON object in a file of a checkpoint; ValueError names the file when
    it holds none."""
    try:
        value = json.loads(file.read_text())
    except (ValueError, RecursionError) as e:
        raise ValueError(f"{file} is not JSON: {e}") from None
    if not isinstance(value, dict):
        raise ValueError(f"{file} holds no JSON object")
    return value


def file_inside(name: object, where: str) -> str:
    """The name of a file as a checkpoint gives it in `where`; ValueError for none and
    for one outside the checkpoint's folder. By the name alone: what lies in a
    snapshot of the Hub is a link to outside itself."""
    if name is None or name == "":
        raise ValueError(f"{where} names no file")
    # A `/` at the end is a whole folder to the Hub's library.
    if not isinstance(name, str) or name.endswith("/"):
        raise ValueError(f"{where} is {name!r}, not a file name")
    path = PurePosixPath(normpath(name))
    if path.is_absolute() or path.parts[:1] == ("..",):
        raise ValueError(f"{where} names a file outside the checkpoint, {name!r}")
    return name


def read_manifest(model_path: Path) -> dict[str, Any] | None:
    """The manifest config.json points at, or None for a plain checkpoint.
    ValueError for a package of a version that is not read right here. A key
    that points nowhere is an error too: the package claims a layout it does
    not have."""
    config_file = model_path / "config.json"
    if not config_file.is_file():
        return None
    extras = read_object(config_file).get("extras")
    if not isinstance(extras, dict) or extras.get("manifest") is None:
        return None
    name = file_inside(extras["manifest"], "config.json: extras.manifest")
    file = model_path / name
    # Not Path.is_file, which raises for a long name before Python 3.14.
    if not isfile(file):
        raise FileNotFoundError(
            f"config.json names extras.manifest {name!r}, not found"
        )
    manifest = read_object(file)
    # First: a version that is not known may keep its parts elsewhere.
    _check_version(manifest, file)
    if not isinstance(manifest.get("parts"), dict):
        raise ValueError(f"{file} is not a package manifest (no parts object)")
    return manifest


def _check_version(manifest: dict[str, Any], file: Path) -> None:
    found, version = manifest.get("format"), manifest.get("version")
    if found != FORMAT:
        raise ValueError(f"{file} names the format {found!r}, not {FORMAT!r}")
    if type(version) is not int:
        raise ValueError(f"{file} names no version of the layout, but {version!r}")
    needed = manifest.get("compatible_from")
    if needed is not None and (type(needed) is not int or not 0 < needed <= version):
        raise ValueError(
            f"{file}: compatible_from is {needed!r}, no version up to its own, {version}"
        )
    oldest, newest = VERSIONS[0], VERSIONS[-1]
    if version in VERSIONS:
        return
    if version < oldest:
        raise ValueError(
            f"the package has layout version {version}, and this mlx-beam reads "
            f"none before version {oldest}; use a newer revision of the package, or "
            "the checkpoint it was built from"
        )
    if type(needed) is int and needed <= newest:
        return
    needs = needed if type(needed) is int else version
    raise ValueError(
        f"the package has layout version {version} and needs an mlx-beam that reads "
        f"version {needs}; this one reads version {newest}, so update mlx-beam"
        + _own_words(manifest, "incompatible")
    )


def describe_version(manifest: dict[str, Any]) -> str:
    """The layout version for the log of the start; of a package newer than
    this mlx-beam also what the package says is missing here."""
    version, newest = manifest["version"], VERSIONS[-1]
    if version <= newest:
        return f"layout version {version}"
    return (
        f"layout version {version}, read as version {newest}"
        f"{_own_words(manifest, 'compatible')}"
    )


def _own_words(manifest: dict[str, Any], kind: str) -> str:
    """What the package tells an mlx-beam older than itself, as an addition to a
    message: `compatible` to one that loads it, `incompatible` to one that does
    not."""
    notes = manifest.get("notes")
    older = notes.get("older_versions") if isinstance(notes, dict) else None
    text = older.get(kind) if isinstance(older, dict) else None
    if not isinstance(text, str):
        return ""
    line = one_line(text, MAX_NOTE)
    return f'; the package says: "{line}"' if line else ""


def part(manifest: dict[str, Any] | None, name: str) -> dict[str, Any] | None:
    entry = (manifest or {}).get("parts", {}).get(name)
    return entry if isinstance(entry, dict) else None


def sha256_of(file: Path) -> str:
    digest = hashlib.sha256()
    with open(file, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_part_file(model_path: Path, name: str, entry: dict[str, Any]) -> Path:
    """The part's file, checked against the manifest's SHA-256 when it has
    one. A mismatch is an error, not a warning: the bytes are not what the
    package was measured with."""
    file = model_path / entry["file"]
    if not file.is_file():
        raise FileNotFoundError(
            f"manifest names parts.{name}.file {entry['file']}, not found"
        )
    expected = entry.get("sha256")
    if expected:
        actual = sha256_of(file)
        if actual != expected:
            raise ValueError(
                f"parts.{name}: {entry['file']} has sha256 {actual[:12]}…, the "
                f"manifest says {expected[:12]}…"
            )
    return file


def read_generation_config(model_path: Path) -> dict[str, Any]:
    """generation_config.json, empty for a checkpoint without one. ValueError
    names the file and the way out when it cannot be read, holds no JSON object,
    or an end token or `do_sample` without a clear meaning."""
    file = model_path / GENERATION_CONFIG
    try:
        if file.exists():
            values = _read_generation_values(file)
        elif file.is_symlink():
            raise ValueError(f"{file} is a link to nothing")
        else:
            return {}
    except OSError as e:
        reason = f"{file} cannot be read: {e.strerror or e}"
        raise generation_config_error(file, reason) from e
    except ValueError as e:
        raise generation_config_error(file, str(e)) from None
    return values


def generation_config_error(file: Path, reason: str) -> ValueError:
    """The error for this file with the way out."""
    # Not to write into a link: in the cache of the Hub other revisions share its
    # target. Nor to remove the file: the next start would fetch it again.
    replaced = "link, not its target," if file.is_symlink() else "file"
    return ValueError(
        f"{reason}; replace the {replaced} with a corrected file, or with one that "
        "holds {} to start with beam's defaults"
    )


def check_end_tokens(model_path: Path, vocab_size: int | None) -> None:
    """ValueError for an end token of generation_config.json that is no id of a
    model with this vocabulary; None: the size is not known."""
    ends = _end_tokens(read_generation_config(model_path))
    beyond = [end for end in ends if vocab_size is not None and end >= vocab_size]
    if beyond:
        file = model_path / GENERATION_CONFIG
        raise generation_config_error(
            file,
            f"{file}: eos_token_id {beyond[0]} is no token id of this model, whose "
            f"vocabulary has {vocab_size}",
        )


def _end_tokens(values: dict[str, Any]) -> list[Any]:
    ends = values.get("eos_token_id")
    if ends is None:
        return []
    return ends if isinstance(ends, list) else [ends]


def _read_generation_values(file: Path) -> dict[str, Any]:
    if not file.is_file():
        # A folder, or a pipe, which would wait for a writer.
        raise ValueError(f"{file} is no file")
    values = read_object(file)
    # `type`, since True is an int as well.
    if any(type(end) is not int or end < 0 for end in _end_tokens(values)):
        raise ValueError(
            f"{file}: eos_token_id is {values['eos_token_id']!r}, not a token id or a "
            "list of them"
        )
    sampled = values.get("do_sample")
    if sampled is not None and not isinstance(sampled, bool):
        raise ValueError(f"{file}: do_sample is {sampled!r}, not true or false")
    return values

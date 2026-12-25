"""The package layout as the engine reads it: config.json names the manifest
(`extras.manifest`), the manifest names the parts (`parts.<name>` with a
file, a SHA-256 and what the part carries). A checkpoint without the key is
a plain MLX checkpoint and every reader falls back to its own defaults.

Two fields say who reads a package right: `version`, the definition it was
built by, and `compatible_from`, the oldest version a reader has to know for
it. Each version is fixed, a field more is a new one.

The block `mlx_beam` says which mlx-beam serves it, whatever the version:
`runs_from`, the first that serves it right, `full_from`, the first that does
all it names, a `note` on what an older one lacks, and `choices`, how beam works
best with it (choice.py). What is not known is null.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from os.path import isfile
from pathlib import Path, PurePosixPath
from typing import Any

from packaging.version import Version

from mlx_beam import __version__
from mlx_beam.choice import Choices
from mlx_beam.foreign_text import one_line, shown

FORMAT = "beam"
# The versions of the layout that are read here, oldest first.
VERSIONS = (2,)
GENERATION_CONFIG = "generation_config.json"
BLOCK = "mlx_beam"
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
        raise ValueError(f"{where} is {shown(name)}, not a file name")
    refuse_outside(name, where)
    return name


def refuse_outside(name: str, where: str) -> None:
    """ValueError for a name that is no path below the checkpoint's folder, and for no
    other: whether it names a file is for who reads that."""
    path = PurePosixPath(name)
    # Nothing is resolved here, so no `..` is taken at all.
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(
            f"{where} names a file outside the checkpoint, {name!r}; a path in it has "
            "no '..' and does not begin with '/'"
        )


def manifest_name(model_path: Path) -> str | None:
    """The manifest's file as config.json names it; None for a plain checkpoint."""
    config_file = model_path / "config.json"
    if not config_file.is_file():
        return None
    extras = read_object(config_file).get("extras")
    if not isinstance(extras, dict) or extras.get("manifest") is None:
        return None
    return file_inside(extras["manifest"], "config.json: extras.manifest")


def read_manifest(model_path: Path) -> dict[str, Any] | None:
    """The manifest config.json points at, or None for a plain checkpoint.
    ValueError for a package that this mlx-beam does not read or serve right. A
    key that points nowhere is an error too: the package claims a layout it
    does not have."""
    name = manifest_name(model_path)
    if name is None:
        return None
    file = model_path / name
    # Not Path.is_file, which raises for a long name before Python 3.14.
    if not isfile(file):
        raise FileNotFoundError(
            f"config.json names extras.manifest {name!r}, not found"
        )
    manifest = read_object(file)
    # First: a version that is not known may keep its parts elsewhere.
    _check_version(manifest, file)
    needed = _needs_newer(manifest, "runs_from")
    if needed is not None and _is_a_release():
        raise ValueError(
            f"the package runs from mlx-beam {needed} on, and this is {__version__}; "
            f"update mlx-beam{_note(manifest)}"
        )
    if not isinstance(manifest.get("parts"), dict):
        raise ValueError(f"{file} is not a package manifest (no parts object)")
    for name, entry in manifest["parts"].items():
        # Whoever reads the part: a package has no business outside its folder.
        if isinstance(entry, dict) and isinstance(entry.get("file"), str):
            refuse_outside(entry["file"], f"the manifest's parts.{name}")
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
    try:
        release = _needs_newer(manifest, "runs_from")
    except ValueError:
        release = None
    raise ValueError(
        f"the package has layout version {version} and needs an mlx-beam that reads "
        f"version {needs}; this one, {__version__}, reads version {newest}, so update "
        "mlx-beam"
        + (f" to {release} or newer" if release is not None else "")
        + _note(manifest)
    )


def _is_a_release() -> bool:
    """Whether this is a published version, an alpha included. The number of any
    other build does not tell what it can do: after 0.1.0 it is 0.1.1.devN,
    whatever release comes next."""
    this = Version(__version__)
    return this.dev is None and this.local is None


def _this_release() -> Version:
    """The release this mlx-beam counts as. A development build counts as the one
    its number leads to, though it sorts before that."""
    return Version(__version__.partition(".dev")[0])


def _needs_newer(manifest: dict[str, Any], field: str) -> Version | None:
    """The version of mlx-beam that `field` of the block names, when this one is
    older. ValueError for one that cannot be read."""
    block = manifest.get(BLOCK)
    if block is None:
        return None
    if not isinstance(block, dict):
        raise ValueError(f"the manifest's {BLOCK} is no object")
    text = block.get(field)
    if text is None:
        return None
    try:
        named = Version(text) if isinstance(text, str) else None
    except ValueError:
        named = None
    if named is None:
        raise ValueError(
            f"the manifest's {BLOCK}.{field} is {shown(text)}, no version of mlx-beam"
        )
    return named if _this_release() < named else None


def describe_version(manifest: dict[str, Any]) -> str:
    version, newest = manifest["version"], VERSIONS[-1]
    read_as = f", read as version {newest}" if version > newest else ""
    return f"layout version {version}{read_as}"


def choices(manifest: dict[str, Any] | None) -> Choices:
    """The choices of this start, with what the package names for them."""
    return Choices(((manifest or {}).get(BLOCK) or {}).get("choices"))


def doubts(manifest: dict[str, Any]) -> list[str]:
    """Why the versions leave open whether all of the package works here."""
    version, newest = manifest["version"], VERSIONS[-1]
    found = []
    if version > newest:
        found.append(
            f"the package is built for a newer mlx-beam: {__version__} reads layout "
            f"version {version} as version {newest} and may not use all of it"
        )
    if early := _too_early(manifest):
        # Said once: `describe` says it with the version that does all.
        found.append(early + ("" if _in_full(manifest) else _note(manifest)))
    return [one_line(text) for text in found]


def _too_early(manifest: dict[str, Any]) -> str | None:
    """That the package calls this development build too old; a release stops there."""
    needed = _needs_newer(manifest, "runs_from")
    if needed is None:
        return None
    return (
        f"the package runs from mlx-beam {needed} on, and this is {__version__}, a "
        "development build that may not have what it needs"
    )


def _in_full(manifest: dict[str, Any]) -> str | None:
    """From when on mlx-beam does all that the package names, when this one is older.
    A version that cannot be read says nothing here; `describe` reports it."""
    try:
        full = _needs_newer(manifest, "full_from")
    except ValueError:
        return None
    if full is None:
        return None
    return (
        f"mlx-beam does all that the package names from {full} on, and this is "
        f"{__version__}"
    )


def behind_a_refusal(manifest: dict[str, Any] | None) -> str:
    """What to add wherever the start stops: an mlx-beam that the package names, or was
    built for, may do what this one cannot."""
    if manifest is None:
        return ""
    newer = _in_full(manifest) or _too_early(manifest)
    if newer is None and manifest["version"] > VERSIONS[-1]:
        newer = "the package is built for a newer mlx-beam"
    return f"; {newer}{_note(manifest)}" if newer else ""


def describe(manifest: dict[str, Any], made: Choices) -> dict[str, Any]:
    """The layout version of a package and, once the choices are made, what of it
    this mlx-beam does not know or cannot do, or may not, each with the reason."""
    unused = [*doubts(manifest), *made.missed]
    if unknown := one_line(", ".join(made.unknown()), MAX_NOTE):
        unused.append(f"choices: mlx-beam {__version__} does not know {unknown}")
    try:
        _needs_newer(manifest, "full_from")
    except ValueError as e:
        unused.append(str(e))
    if newer := _in_full(manifest):
        unused.append(newer + _note(manifest))
    return {
        "layout_version": manifest["version"],
        "not_used": [one_line(text) for text in unused],
    }


def _note(manifest: dict[str, Any]) -> str:
    """The package's own words on what needs a newer mlx-beam, as an addition to a
    message."""
    block = manifest.get(BLOCK)
    text = block.get("note") if isinstance(block, dict) else None
    if not isinstance(text, str):
        return ""
    line = one_line(text, MAX_NOTE)
    return f'; the package says: "{line}"' if line else ""


def part(manifest: dict[str, Any] | None, name: str) -> dict[str, Any] | None:
    """The manifest's entry for a part, which names its file; None for a part the
    package does not have. ValueError for an entry that is none."""
    entry = (manifest or {}).get("parts", {}).get(name)
    if entry is None:
        return None
    where = f"the manifest's parts.{name}"
    if not isinstance(entry, dict):
        raise ValueError(f"{where} is {shown(entry)}, no object")
    file_inside(entry.get("file"), where)
    return entry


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
    file = _part_file(model_path, name, entry)
    _check_sum(name, entry, lambda: sha256_of(file))
    return file


def read_part(model_path: Path, name: str, entry: dict[str, Any]) -> bytes:
    """What the file of a small part holds, checked as `verify_part_file` does. Read
    once, so that what is used is what was checked."""
    content = _part_file(model_path, name, entry).read_bytes()
    _check_sum(name, entry, lambda: hashlib.sha256(content).hexdigest())
    return content


def _part_file(model_path: Path, name: str, entry: dict[str, Any]) -> Path:
    file = model_path / entry["file"]
    if not file.is_file():
        raise FileNotFoundError(
            f"manifest names parts.{name}.file {entry['file']}, not found"
        )
    return file


def _check_sum(name: str, entry: dict[str, Any], digest: Callable[[], str]) -> None:
    expected = entry.get("sha256")
    if expected is None:
        return
    if not isinstance(expected, str):
        raise ValueError(f"the manifest's parts.{name}.sha256 is no text")
    actual = digest()
    if actual != expected.lower():
        raise ValueError(
            f"{entry['file']} has sha256 {actual[:12]}…, the manifest says "
            f"{expected[:12]}…"
        )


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
    """ValueError for an end token that is no id of a model with this vocabulary;
    None: the size is not known. The loader takes the end tokens of
    generation_config.json, else those of config.json."""
    file, error = model_path / GENERATION_CONFIG, generation_config_error
    values = read_generation_config(model_path)
    if not _end_tokens(values):
        file, error = model_path / "config.json", _config_error
        values = read_object(file)
        try:
            _check_ids(values, file)
        except ValueError as e:
            raise error(file, str(e)) from None
    ends = _end_tokens(values)
    beyond = [end for end in ends if vocab_size is not None and end >= vocab_size]
    if beyond:
        raise error(
            file,
            f"{file}: eos_token_id {beyond[0]} is no token id of this model, whose "
            f"vocabulary has {vocab_size}",
        )


def _config_error(file: Path, reason: str) -> ValueError:
    return ValueError(
        f"{reason}; correct it, or name the end tokens in {GENERATION_CONFIG}"
    )


def _end_tokens(values: dict[str, Any]) -> list[Any]:
    ends = values.get("eos_token_id")
    if ends is None:
        return []
    return ends if isinstance(ends, list) else [ends]


def _check_ids(values: dict[str, Any], file: Path) -> None:
    # `type`, since True is an int as well.
    if any(type(end) is not int or end < 0 for end in _end_tokens(values)):
        raise ValueError(
            f"{file}: eos_token_id is {values['eos_token_id']!r}, not a token id or a "
            "list of them"
        )


def _read_generation_values(file: Path) -> dict[str, Any]:
    if not file.is_file():
        # A folder, or a pipe, which would wait for a writer.
        raise ValueError(f"{file} is no file")
    values = read_object(file)
    _check_ids(values, file)
    sampled = values.get("do_sample")
    if sampled is not None and not isinstance(sampled, bool):
        raise ValueError(f"{file}: do_sample is {sampled!r}, not true or false")
    return values

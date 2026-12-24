"""A checkpoint from the Hub in three steps: config.json, every file but the
weights, then the weights that this start can use. Each step comes from the
commit of the first. A folder is taken as it is."""

from __future__ import annotations

import logging
import re
from collections.abc import Sequence
from fnmatch import fnmatch
from glob import escape
from pathlib import Path
from typing import Any

import mlx.core as mx
from huggingface_hub import HfApi, constants, get_cached_repo_tree
from huggingface_hub.errors import (
    CachedRepoTreeNotFoundError,
    HfHubHTTPError,
    IncompleteSnapshotError,
    LocalEntryNotFoundError,
)

from mlx_beam import modalities
from mlx_beam._vendor.mlx_lm import utils
from mlx_beam.engine.proposer import bundled_head_names
from mlx_beam.foreign_text import one_line
from mlx_beam.package import read_manifest, read_object

logger = logging.getLogger("beam.download")

INDEX = "model.safetensors.index.json"
# What the loader reads of the weights, in the checkpoint's root only.
TRUNK = "model*.safetensors"
WITHOUT_WEIGHTS = [p for p in utils.DEFAULT_ALLOW_PATTERNS if p != TRUNK]


def fetch_config(model: str) -> Path:
    """The folder of the model, or for a repo id the snapshot of its newest
    commit with config.json in it."""
    path = Path(model)
    if path.exists():
        return path
    if model.startswith(("/", ".", "~")):
        raise FileNotFoundError(f"--model {model}: no such folder")
    try:
        return Path(utils.snapshot_download(model, allow_patterns=["config.json"]))
    except Exception as e:  # noqa: BLE001 - see _refusal
        raise _refusal(model, e) from e


def fetch_without_weights(model: str, folder: Path) -> Path:
    """`folder`, from `fetch_config`, with every file but the weights: enough for
    the checks of the start, and there in seconds."""
    return _fetch(model, folder, WITHOUT_WEIGHTS)


def fetch_weights(model: str, folder: Path, *, bare_model: Any, drafts: bool) -> Path:
    """`folder` with the weights: the model's own, the draft head it bundles and,
    where an installed package serves its images, their part. When the last two
    cannot be had, a start goes on without them, unless `drafts` asks for the
    head. OSError says what is missing."""
    head = _head_files(folder)
    if not Path(model).exists():
        names = [*head, *_image_files(folder, bare_model)]
        try:
            folder = _fetch(model, folder, [TRUNK], names)
        except NotCached as e:
            needed = head if drafts else []
            if any(_is_trunk(name) or name in needed for name in e.missing):
                raise
            logger.warning("%s; the start goes on without", one_line(e))
            return folder
    absent = [name for name in head if not (folder / name).is_file()]
    if absent and not drafts:
        said = (
            f"--model {model}: the checkpoint names {_some(absent)} for its draft "
            "head and does not have it"
        )
        logger.warning("%s; the start goes on without", one_line(said))
    return folder


class NotCached(IncompleteSnapshotError):
    """Files of the commit that are not on this machine and did not come."""

    def __init__(
        self,
        model: str,
        folder: Path,
        missing: list[str],
        why: str,
        cause: BaseException,
    ):
        super().__init__(
            f"--model {model}: {_some(missing)} not in the cache, and {why} "
            f"({type(cause).__name__}: {cause})",
            str(folder),
        )
        self.missing = missing


def _some(names: list[str]) -> str:
    more = f" and {len(names) - 3} more" if len(names) > 3 else ""
    return ", ".join(names[:3]) + more


def _refusal(model: str, error: Exception) -> OSError:
    """The library's error with the flag in front: its own class where files are
    not in the cache, one class for all that the network and the Hub raise."""
    if isinstance(error, IncompleteSnapshotError):
        return IncompleteSnapshotError(f"--model {model}: {error}", error.snapshot_path)
    if isinstance(error, LocalEntryNotFoundError):
        return LocalEntryNotFoundError(f"--model {model}: {error}")
    return ConnectionError(
        f"--model {model}: cannot be fetched: {type(error).__name__}: {error}"
    )


def _fetch(
    model: str, folder: Path, patterns: list[str], names: Sequence[str] = ()
) -> Path:
    """`folder` with every file that matches and those of the names."""
    if Path(model).exists():
        return folder
    missing = _missing(model, folder, patterns, names)
    if missing == []:
        return folder
    # Without a listing the library sees what the patterns stand for.
    wanted = [*patterns, *names] if missing is None else [escape(n) for n in missing]
    why, cause = "there is no connection to the Hub", _no_connection(model, folder)
    if cause is None:
        try:
            return Path(
                utils.snapshot_download(
                    model, revision=_commit(folder), allow_patterns=wanted
                )
            )
        except Exception as e:  # noqa: BLE001 - see _refusal
            missing = _missing(model, folder, patterns, names)
            if missing is None:
                raise _refusal(model, e) from e
            why, cause = "the download failed", e
            if isinstance(e, LocalEntryNotFoundError) and e.__cause__:
                # Its own text says no more than to check the network.
                cause = e.__cause__
    if missing is None:
        # Not the shards in the root: an index of another conversion names some
        # that never were there, and the load tells which it needs.
        missing = [
            name
            for name in names
            if not _is_trunk(name) and not (folder / name).is_file()
        ]
    if missing:
        raise NotCached(model, folder, missing, why, cause) from cause
    return folder


def _no_connection(model: str, folder: Path) -> Exception | None:
    """Why the Hub cannot be reached, or None when it answers, with an error too:
    the library tries again after one. Asked first, since without a connection
    the library waits 23 s for a file (2026-12-08) and names none; and asked
    again, since one broken connection is no lost network."""
    commit = _commit(folder)
    if commit is None:
        return None
    lost = None
    for _ in range(2):
        try:
            HfApi().repo_info(
                model, revision=commit, timeout=constants.HF_HUB_ETAG_TIMEOUT
            )
        except HfHubHTTPError:
            return None
        except Exception as e:  # noqa: BLE001 - a transport's have no class in common
            lost = e
        else:
            return None
    return lost


def _missing(
    model: str, folder: Path, patterns: list[str], names: Sequence[str]
) -> list[str] | None:
    """The files of the commit that were asked for and are not in its folder, by
    the listing the library keeps; None without one."""
    if _commit(folder) is None:
        return None
    try:
        listed = [f.path for f in get_cached_repo_tree(model, revision=folder.name)]
    except CachedRepoTreeNotFoundError:
        return None
    # A `*` reaches into folders too, where the loader reads no weights.
    asked = [
        file
        for file in listed
        if file in names
        or any(_is_trunk(file) if p == TRUNK else fnmatch(file, p) for p in patterns)
    ]
    return [file for file in asked if not (folder / file).is_file()]


def _commit(folder: Path) -> str | None:
    """The commit a Hub snapshot folder is named after; None for another folder."""
    if folder.parent.name == "snapshots" and re.fullmatch(r"[0-9a-f]{40}", folder.name):
        return folder.name
    return None


def _head_files(folder: Path) -> list[str]:
    try:
        return bundled_head_names(folder)[0]
    except (OSError, ValueError):
        return []


def _image_files(folder: Path, bare_model: Any) -> list[str]:
    """The files of the image part outside the model's own, when something here
    serves them: the one the package manifest names, and what the index names,
    which the image package reads, and no one else is known to read."""
    config = read_object(folder / "config.json")
    if not modalities.serves_images(bare_model, config):
        return []
    parts = (read_manifest(folder) or {}).get("parts", {})
    named = {
        name: entry["file"]
        for name, entry in parts.items()
        if isinstance(entry, dict) and isinstance(entry.get("file"), str)
    }
    images = {named.pop("vision")} if "vision" in named else set()
    others = {*_head_files(folder), *named.values()}
    files = images | (set(_weight_map(folder).values()) - others)
    return sorted(file for file in files if not _is_trunk(file))


def _weight_map(folder: Path) -> dict[str, str]:
    """The index: the file of each tensor. Empty without one, and with a warning
    for one that cannot be read: the loader itself does without."""
    index = folder / INDEX
    if not index.is_file():
        return {}
    try:
        weight_map = read_object(index).get("weight_map")
        if isinstance(weight_map, dict) and all(
            isinstance(file, str) for file in weight_map.values()
        ):
            return weight_map
        problem = f"{index} names no file for each tensor"
    except (OSError, ValueError) as e:
        problem = str(e)
    logger.warning("%s; the start goes on without the index", one_line(problem))
    return {}


def _is_trunk(name: str) -> bool:
    return "/" not in name and fnmatch(name, TRUNK)


def missing_shards(folder: Path) -> list[str]:
    """The files of the model's own weights that the index names, that are not
    there and whose tensors no other file has: why a load failed. An index of
    another conversion names files that never were there."""
    weight_map = _weight_map(folder)
    files = sorted({f for f in weight_map.values() if _is_trunk(f)})
    absent = [f for f in files if not (folder / f).is_file()]
    if not absent:
        return []
    present: set[str] = set()
    for file in folder.glob(TRUNK):
        try:
            present.update(mx.load(str(file)))  # Lazy: the names of the header.
        except (OSError, RuntimeError, ValueError):
            continue  # Broken: nothing in it is there.
    lost = {f for name, f in weight_map.items() if name not in present}
    return [f for f in absent if f in lost]

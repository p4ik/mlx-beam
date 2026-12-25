"""A checkpoint from the Hub in steps: config.json and the package manifest it
names, every file but the weights, then the weights that this start can use. Each
step comes from the commit of the first. A folder is taken as it is."""

from __future__ import annotations

import logging
import re
from collections.abc import Callable, Sequence
from fnmatch import fnmatch
from functools import partial
from glob import escape
from os.path import isfile
from pathlib import Path
from typing import Any

import mlx.core as mx
from huggingface_hub import (
    HfApi,
    constants,
    get_cached_repo_tree,
    get_hf_file_metadata,
    hf_hub_url,
    snapshot_download,
)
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
from mlx_beam.package import (
    file_inside,
    manifest_name,
    part,
    read_manifest,
    read_object,
)

logger = logging.getLogger("beam.download")

# Questions to the Hub before it counts as gone (placeholder).
ATTEMPTS = 2
NO_CONNECTION = "there is no connection to the Hub"
# MLXLM_USE_MODELSCOPE puts another source in its place, which has its own rules.
IS_FROM_THE_HUB = utils.snapshot_download is snapshot_download

INDEX = "model.safetensors.index.json"
# What the loader reads of the weights, in the checkpoint's root only.
TRUNK = "model*.safetensors"
CODE = "*.py"
# Nothing here reads a *.jsonl file.
WITHOUT_WEIGHTS = [
    p for p in utils.DEFAULT_ALLOW_PATTERNS if p not in (TRUNK, CODE, "*.jsonl")
]


def fetch_config(model: str) -> tuple[Path, Exception | None]:
    """The folder of the model, or for a repo id the snapshot of its newest commit
    with config.json in it, or the newest that the cache knows. Behind it the error of
    the Hub at this first question, or why it gave no answer, for the next steps."""
    path = Path(model)
    if path.exists():
        return path, None
    if model.startswith(("/", ".", "~")):
        raise FileNotFoundError(f"--model {model}: no such folder")
    config = partial(utils.snapshot_download, model, allow_patterns=["config.json"])
    newest: list[str | None] = []

    def ask() -> None:
        """As the library asks, which sets no limit for this question."""
        info = HfApi().repo_info(
            model,
            revision=constants.DEFAULT_REVISION,
            timeout=constants.HF_HUB_ETAG_TIMEOUT,
        )
        newest.append(info.sha)

    first = error = _error_of(ask) if IS_FROM_THE_HUB else None
    if error is None:
        try:
            folder = Path(config())
        except Exception as e:  # noqa: BLE001 - see _refusal
            # An error of the Hub, as it is or as what kept the library from an
            # answer, or any other than these: the connection broke.
            is_behind = isinstance(
                e, (HfHubHTTPError, LocalEntryNotFoundError)
            ) or not isinstance(e, (OSError, ValueError))
            if not (is_behind and IS_FROM_THE_HUB):
                raise _refusal(model, e, _text(e)) from e
            error = e
            if isinstance(e, LocalEntryNotFoundError) and e.__cause__:
                error = e.__cause__
        else:
            if newest and newest[-1] not in (None, folder.name):
                # After an error the library takes the last commit without a word.
                said = (
                    f"--model {model}: the Hub names commit {newest[-1]}, but the "
                    f"start uses commit {folder.name}"
                )
                logger.warning("%s", one_line(said))
            return folder, None
    why = _because(_trouble(error), error)
    try:
        folder = Path(config(local_files_only=True))
    except Exception as e:  # noqa: BLE001 - see _refusal
        said = f"config.json is not in the cache, and {why}"
        raise _refusal(model, e, said) from error
    said = f"--model {model}: {why}; the start uses commit {folder.name} from the cache"
    logger.warning("%s", one_line(said))
    # Not a connection that broke once behind the question: the next step asks again.
    return folder, first


def fetch_manifest(model: str, folder: Path, *, error: Exception | None = None) -> Path:
    """`folder`, from `fetch_config` as `error` is, with the package manifest that its
    config.json names, if it names one."""
    name = manifest_name(folder)
    return folder if name is None else _fetch(model, folder, [], [name], error=error)


def fetch_without_weights(
    model: str, folder: Path, *, runs_code: bool, error: Exception | None = None
) -> Path:
    """`folder`, from `fetch_config` as `error` is, with every file but the weights:
    enough for the checks of the start, and there in seconds. The checkpoint's code
    only when it may run. The KV profile of a package comes by its name, whatever that
    is; who reads it says what a missing one means."""
    code = [CODE] if runs_code else []
    profile = _profile_files(folder)
    try:
        folder = _fetch(model, folder, [*WITHOUT_WEIGHTS, *code], profile, error=error)
    except NotCached as e:
        if any(name not in profile for name in e.missing):
            raise
        logger.warning("%s", one_line(e))
    if not Path(model).exists() and _commit(folder) and _listed(model, folder) is None:
        said = (
            f"--model {model}: there is no listing of commit {folder.name}, so the "
            "start cannot tell which files are missing"
        )
        logger.warning("%s", one_line(said))
    return folder


def fetch_weights(
    model: str,
    folder: Path,
    *,
    bare_model: Any,
    drafts: bool,
    error: Exception | None = None,
) -> Path:
    """`folder` with the weights: the model's own, the draft head it bundles and,
    where an installed package serves its images, their part. When the last two
    cannot be had, a start goes on without them, unless `drafts` asks for the
    head. OSError says what is missing."""
    head, missed = _head_files(folder), []
    if not Path(model).exists():
        listed = _listed(model, folder)
        absent = [n for n in head if not isfile(folder / n)]
        unknown = [n for n in absent if listed is not None and n not in listed]
        if unknown and drafts:
            # Before gigabytes come that this start cannot use.
            raise FileNotFoundError(_no_head(model, unknown))
        folder = _fetch(model, folder, [TRUNK], head if drafts else [], error=error)
        # Each part alone: a file that does not come ends the download of all that
        # were asked for with it.
        for names in (head, _image_files(folder, bare_model)):
            try:
                if names:
                    folder = _fetch(model, folder, [], names, error=error)
            except OSError as e:
                logger.warning("%s; the start goes on without", one_line(e))
                missed += names
    # Not Path.is_file, which raises for a long name before Python 3.14.
    absent = [n for n in head if n not in missed and not isfile(folder / n)]
    if absent and not drafts:
        said = one_line(_no_head(model, absent))
        logger.warning("%s; the start goes on without", said)
    return folder


def _no_head(model: str, names: list[str]) -> str:
    return (
        f"--model {model}: the checkpoint names {_some(names)} for its draft head and "
        "does not have it"
    )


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
            f"--model {model}: {_some(missing)} not in the cache, and "
            f"{_because(why, cause)}",
            str(folder),
        )
        self.missing = missing


def _some(names: list[str]) -> str:
    more = f" and {len(names) - 3} more" if len(names) > 3 else ""
    return ", ".join(names[:3]) + more


def _trouble(error: BaseException | None) -> str:
    is_answer = isinstance(error, HfHubHTTPError)
    return "the Hub answers with an error" if is_answer else NO_CONNECTION


def _because(why: str, cause: BaseException) -> str:
    return f"{why} ({type(cause).__name__}: {_text(cause)})"


def _text(error: BaseException) -> str:
    """Without the query of an address: that of a signed one is a key for a time."""
    return re.sub(r"(https?://[^\s?]*)\?\S*", r"\1", str(error))


def _refusal(model: str, error: Exception, said: str) -> OSError:
    """The library's error with the flag in front: its own class where files are
    not in the cache, which `said` puts into words, one class for all that the
    network and the Hub raise."""
    if isinstance(error, IncompleteSnapshotError):
        return IncompleteSnapshotError(f"--model {model}: {said}", error.snapshot_path)
    if isinstance(error, LocalEntryNotFoundError):
        return LocalEntryNotFoundError(f"--model {model}: {said}")
    return ConnectionError(
        f"--model {model}: cannot be fetched: {type(error).__name__}: {_text(error)}"
    )


def _fetch(
    model: str,
    folder: Path,
    patterns: list[str],
    names: Sequence[str] = (),
    *,
    error: Exception | None,
) -> Path:
    """`folder` with every file that matches and those of the names. `error` is what
    `fetch_config` gave: after no answer the Hub is not asked again, and after an
    error only for a file that is known to be missing."""
    if Path(model).exists():
        return folder
    missing = _missing(model, folder, patterns, names)
    if missing == []:
        return folder
    # Without a listing the library sees what the patterns stand for.
    wanted = (
        [*patterns, *map(escape, names)]
        if missing is None
        else [escape(n) for n in missing]
    )
    if missing is not None and isinstance(error, HfHubHTTPError):
        error = None
    asked = (missing or names or ["config.json"])[0]
    cause = error or _no_connection(model, folder, asked)
    why = _trouble(cause)
    if cause is None:
        try:
            return Path(
                utils.snapshot_download(
                    model, revision=_commit(folder), allow_patterns=wanted
                )
            )
        except Exception as e:  # noqa: BLE001 - see _refusal
            missing = _missing(model, folder, patterns, names)
            # Some versions of the library pass on the Hub's error for a listing.
            if missing is None and not isinstance(e, HfHubHTTPError):
                raise _refusal(model, e, _text(e)) from e
            why, cause = "the download failed", e
            if isinstance(e, LocalEntryNotFoundError) and e.__cause__:
                # Its own text says no more than to check the network.
                cause = e.__cause__
    if missing is None:
        # Not the shards in the root: an index of another conversion names some
        # that never were there, and the load tells which it needs.
        missing = [
            name for name in names if not _is_trunk(name) and not isfile(folder / name)
        ]
    if missing:
        raise NotCached(model, folder, missing, why, cause) from cause
    return folder


def _no_connection(model: str, folder: Path, name: str) -> Exception | None:
    """Why the Hub gives no answer for this file, or None when it does. Asked first,
    since without an answer the library waits 23 s between its tries (2026-12-08) and
    up to 60 s in each, and names no file."""
    commit = _commit(folder)
    if commit is None:
        return None
    url, limit = hf_hub_url(model, name, revision=commit), constants.HF_HUB_ETAG_TIMEOUT
    error = _error_of(partial(get_hf_file_metadata, url, timeout=limit))
    # An error is an answer: the library tries again after one.
    return None if isinstance(error, HfHubHTTPError) else error


def _error_of(ask: Callable[[], Any]) -> Exception | None:
    """The error that the Hub answers with, or why it does not answer. Asked again
    then, since one broken connection is no lost network."""
    lost = None
    for _ in range(ATTEMPTS):
        try:
            ask()
        except HfHubHTTPError as e:
            return e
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
    listed = _listed(model, folder)
    if listed is None:
        return None
    # A `*` reaches into folders too, where the loader reads no weights.
    asked = [
        file
        for file in listed
        if file in names
        or any(_is_trunk(file) if p == TRUNK else fnmatch(file, p) for p in patterns)
    ]
    return [file for file in asked if not isfile(folder / file)]


def _listed(model: str, folder: Path) -> list[str] | None:
    if _commit(folder) is None:
        return None
    try:
        return [f.path for f in get_cached_repo_tree(model, revision=folder.name)]
    except CachedRepoTreeNotFoundError:
        return None


def _commit(folder: Path) -> str | None:
    """The commit a Hub snapshot folder is named after; None for another folder."""
    if folder.parent.name == "snapshots" and re.fullmatch(r"[0-9a-f]{40}", folder.name):
        return folder.name
    return None


def _profile_files(folder: Path) -> list[str]:
    try:
        entry = part(read_manifest(folder), "kv_config")
    except ValueError:
        return []  # Who reads the profile says so.
    return [] if entry is None else [entry["file"]]


def _head_files(folder: Path) -> list[str]:
    try:
        return bundled_head_names(folder)[0]
    except (OSError, ValueError):
        return []


def _image_files(folder: Path, bare_model: Any) -> list[str]:
    """The files outside the model's own that the image package will read here."""
    config = read_object(folder / "config.json")
    files = []
    for name in modalities.image_files(bare_model, folder, config):
        try:
            files.append(file_inside(name, f"{INDEX}, for the image part,"))
        except ValueError as e:
            logger.warning("%s; the start goes on without", one_line(e))
    return [file for file in files if not _is_trunk(file)]


def _weight_map(folder: Path) -> dict[str, str]:
    """The index: the file of each tensor. Empty without one, and with a warning
    for one that cannot be read: the loader itself does without. An entry that names
    no file of the checkpoint is left out alone; who needs its tensor refuses it."""
    index = folder / INDEX
    if not index.is_file():
        return {}
    try:
        weight_map = read_object(index).get("weight_map")
        if not isinstance(weight_map, dict):
            raise ValueError(f"{index} names no file for each tensor")
    except (OSError, ValueError) as e:
        logger.warning("%s; the start goes on without the index", one_line(e))
        return {}
    files, problems = {}, []
    for tensor, file in weight_map.items():
        try:
            files[tensor] = file_inside(file, f"{index}, {tensor}")
        except ValueError as e:
            problems.append(str(e))
    if problems:
        more = f" and {len(problems) - 1} more like it" if len(problems) > 1 else ""
        logger.warning(
            "%s; the start goes on without this entry%s", one_line(problems[0]), more
        )
    return files


def _is_trunk(name: str) -> bool:
    return "/" not in name and fnmatch(name, TRUNK)


def missing_shards(folder: Path) -> list[str]:
    """The files of the model's own weights that the index names, that are not
    there and whose tensors no other file has: why a load failed. An index of
    another conversion names files that never were there."""
    weight_map = _weight_map(folder)
    files = sorted({f for f in weight_map.values() if _is_trunk(f)})
    absent = [f for f in files if not isfile(folder / f)]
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

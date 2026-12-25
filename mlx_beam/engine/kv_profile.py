"""A KV profile: a JSON file that says how many bits each layer's KV cache gets.
A checkpoint can ship one, and an operator can write one. A message names the place
and the field, never a value: the file can be another one than was meant."""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

from mlx_beam.engine.kv import (
    PREFILL_MODES,
    VALID_BITS,
    VALID_GROUP_SIZES,
    KVPolicy,
    read_prefill,
)
from mlx_beam.foreign_text import shown
from mlx_beam.package import part, read_part, sha256_of

# Where a checkpoint without a manifest keeps its own, the first that is there.
PLACES = ("kv_config.json", "optiq/kv_config.json")


def read_profile(file: Path) -> KVPolicy:
    """The policy in a profile; ValueError names the file and what is wrong."""
    try:
        content = file.read_bytes()
    except OSError as e:
        raise ValueError(f"{file}: {e}") from None
    return _parse(content, file)


def _parse(content: bytes, file: Path) -> KVPolicy:
    """A layer that a list leaves out, or an object without `bits`, keeps its
    precision."""
    try:
        profile = json.loads(content)
        read = _from_list if isinstance(profile, list) else _from_object
        policy = read(profile)
    except (RecursionError, ValueError) as e:
        raise ValueError(f"{file}: {e}") from None
    return replace(policy, digest=hashlib.sha256(content).hexdigest())


def _from_list(entries: list) -> KVPolicy:
    layers, sizes = {}, set()
    for i, entry in enumerate(entries, 1):
        where = f"entry {i} of the list"
        if not isinstance(entry, dict):
            raise ValueError(f"{where} is no object")
        _check_names(where, entry, ("layer_idx", "bits", "group_size"))
        layer = entry.get("layer_idx")
        if type(layer) is not int:
            raise ValueError(f"{where} needs a whole number as layer_idx")
        # Not null either: a layer that is to stay as it is has no entry.
        layers[layer] = _one_of(VALID_BITS, entry.get("bits"), f"bits in {where}")
        if (size := entry.get("group_size")) is not None:
            sizes.add(_one_of(VALID_GROUP_SIZES, size, f"group_size in {where}"))
    if len(sizes) > 1:
        raise ValueError(f"one group size per profile, the list has {sorted(sizes)}")
    return KVPolicy(layers=layers, **({"group_size": sizes.pop()} if sizes else {}))


def _from_object(profile: Any) -> KVPolicy:
    if not isinstance(profile, dict) or not isinstance(profile.get("layers", {}), dict):
        raise ValueError("expected an object with bits, group_size, layers")
    choices = {
        "bits": VALID_BITS,
        "group_size": VALID_GROUP_SIZES,
        "prefill": PREFILL_MODES,
    }
    _check_names("the object", profile, ("bits", "group_size", "layers", "prefill"))
    # Null says nothing, as in the manifest.
    given = {
        name: _one_of(allowed, profile[name], name)
        for name, allowed in choices.items()
        if profile.get(name) is not None
    }
    if "prefill" in given:
        given["prefill_source"] = "profile"
    layers = {}
    for name, bits in profile.get("layers", {}).items():
        try:
            layer = int(name)
        except ValueError:
            raise ValueError("a name in layers is no number of a layer") from None
        if bits is not None:
            bits = _one_of(VALID_BITS, bits, f"layers, {layer}")
        layers[layer] = bits
    return KVPolicy(layers=layers, **given)


def _one_of(allowed: tuple, value: object, where: str) -> Any:
    # `type`: 8.0 equals 8, and mx.quantize takes no float.
    if type(value) is not type(allowed[0]) or value not in allowed:
        raise ValueError(f"{where} must be one of {allowed}")
    return value


def _check_names(where: str, entry: dict, known: tuple[str, ...]) -> None:
    unknown = [name for name in entry if name not in known]
    if unknown:
        raise ValueError(
            f"{where} has {', '.join(known)}, and no {unknown[0]!r}; it would change "
            "nothing"
        )


def bundled_name(model_path: Path, manifest: dict[str, Any] | None) -> str | None:
    """The profile a checkpoint ships, by its path in the folder: the one its package
    manifest names, and only without a manifest a file in one of the usual places."""
    if manifest is None:
        return next((p for p in PLACES if (model_path / p).is_file()), None)
    entry = part(manifest, "kv_config")
    return None if entry is None else entry["file"]


def bundled_profile(model_path: Path, manifest: dict[str, Any] | None) -> KVPolicy:
    """The policy of the profile a checkpoint ships, what it holds checked against the
    manifest; ValueError where there is none."""
    name = bundled_name(model_path, manifest)
    if name is None:
        raise ValueError("this checkpoint ships no KV profile")
    file = model_path / name
    entry = part(manifest, "kv_config")
    if entry is None:
        policy = read_profile(file)
    else:
        try:
            policy = _parse(read_part(model_path, "kv_config", entry), file)
        except OSError as e:
            raise ValueError(str(e)) from None
    return replace(policy, profile=name)


def is_bundled(
    policy: KVPolicy, model_path: Path, manifest: dict[str, Any] | None
) -> bool:
    """Whether an operator's policy is the profile of the package, for which its
    manifest can name a measured prefill mode: by the bytes, wherever they lay."""
    if policy.digest is None:
        return False
    try:
        entry = part(manifest, "kv_config")
        if entry is None:
            return False
        expected = entry.get("sha256") or sha256_of(model_path / entry["file"])
    except (OSError, ValueError):
        # The operator's profile holds without the package's.
        return False
    return policy.digest == str(expected).lower()


def measured_prefill(manifest: dict[str, Any] | None) -> Any:
    """What a package's manifest names as the prefill it measured for its profile;
    None for nothing. `read_measured` reads it."""
    entry = part(manifest, "kv_config") or {}
    prefill = entry.get("prefill")
    if isinstance(prefill, dict) and prefill.get("mode") is None:
        return None
    return prefill


def read_measured(prefill: object) -> str:
    if not isinstance(prefill, dict):
        raise ValueError(f"it is {shown(prefill)}, no object with a mode")
    return read_prefill(prefill.get("mode"))

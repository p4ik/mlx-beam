"""Every import of beam names something that is there, also one inside a
function that no test runs, and every folder of the packages is a package."""

import ast
from collections.abc import Iterator
from functools import cache
from pathlib import Path

import pytest

from mlx_beam import families

ROOT = Path(__file__).parent.parent
PACKAGES = {
    "mlx_beam": ROOT / "mlx_beam",
    "mlx_beam_vision": ROOT / "packages" / "mlx-beam-vision" / "mlx_beam_vision",
    "tests": ROOT / "tests",
}
SEARCHED = [ROOT / "mlx_beam", ROOT / "packages", ROOT / "tools", ROOT / "tests"]
# hatch-vcs writes it at the build; a clone may not have it yet.
GENERATED = {"mlx_beam._version", "mlx_beam_vision._version"}
# Holds vendored trees only and has no code of its own.
NO_PACKAGE = {PACKAGES["mlx_beam_vision"] / "_vendor"}
# Upstream functions that beam never calls import files it does not ship.
NOT_SHIPPED = [
    "mlx_beam._vendor.mlx_lm.tuner.utils.load_adapters",
    "mlx_beam._vendor.mlx_vlm.quantized.native_affine_batch_linear",
]
SOURCES = sorted(
    path
    for folder in SEARCHED
    for path in folder.rglob("*.py")
    if not {".venv", "node_modules"} & set(path.parts)
)


def _file_of(module: str) -> Path | None:
    """The file of a module of this repository, or None. A folder with code
    below it is a module too, one that only a cache is left in is none."""
    package, *rest = module.split(".")
    path = PACKAGES[package].joinpath(*rest)
    for file in (path.with_suffix(".py"), path / "__init__.py"):
        if file.is_file():
            return file
    return path if any(path.rglob("*.py")) else None


def _bound(statements: list[ast.stmt], module: str) -> Iterator[str]:
    """The names the statements of a module bind at its top level."""
    for node in statements:
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
            yield node.name
        elif isinstance(node, ast.Import):
            yield from (a.asname or a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if alias.name != "*":
                    yield alias.asname or alias.name
                elif (source := _absolute(node, module)).split(".")[0] in PACKAGES:
                    yield from _names(source)
        else:
            yield from (
                n.id
                for n in ast.walk(node)
                if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)
            )
            for part in ("body", "orelse", "finalbody"):
                yield from _bound(getattr(node, part, []), module)
            for handler in getattr(node, "handlers", []):
                yield from _bound(handler.body, module)


@cache
def _names(module: str) -> frozenset[str]:
    file = _file_of(module)
    if file is None or file.is_dir():
        return frozenset()
    body = ast.parse(file.read_text("utf-8")).body
    return frozenset(_bound(body, _module_of(file)))


def _module_of(path: Path) -> str:
    """The name the file is imported by; a script's own name for a tool."""
    for package, folder in PACKAGES.items():
        if path.is_relative_to(folder):
            parts = path.relative_to(folder).with_suffix("").parts
            return ".".join([package, *parts])
    return path.stem


def _absolute(node: ast.ImportFrom, module: str) -> str:
    if not node.level:
        return node.module or ""
    package = module.split(".")[: -node.level]
    return ".".join([*package, *filter(None, [node.module])])


def _loaded_by_name(node: ast.AST) -> str | None:
    """The module an `import_module` with a fixed name loads."""
    if not (isinstance(node, ast.Call) and node.args):
        return None
    called = getattr(node.func, "attr", getattr(node.func, "id", None))
    name = getattr(node.args[0], "value", None)
    return name if called == "import_module" and isinstance(name, str) else None


def _missing(path: Path) -> list[str]:
    """What the file imports from this repository and nobody defines."""
    module, missing = _module_of(path), []
    for node in ast.walk(ast.parse(path.read_text("utf-8"))):
        if isinstance(node, ast.Import):
            wanted = [(alias.name, None) for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            if node.level >= len(module.split(".")):
                missing.append(f"{path.relative_to(ROOT)}:{node.lineno}: no parent")
                continue
            wanted = [(_absolute(node, module), alias.name) for alias in node.names]
        elif loaded := _loaded_by_name(node):
            wanted = [(loaded, None)]
        else:
            continue
        for source, name in wanted:
            if source.split(".")[0] not in PACKAGES or source in GENERATED:
                continue
            found = _file_of(source) is not None and (
                name in (None, "*")
                or name in _names(source)
                or _file_of(f"{source}.{name}") is not None
                or f"{source}.{name}" in GENERATED
            )
            if not found:
                where = f"{path.relative_to(ROOT)}:{node.lineno}"
                missing.append(f"{where}: {source}" + (f".{name}" if name else ""))
    return missing


def test_every_import_of_this_repository_names_something_that_is_there():
    for folder in SEARCHED:
        assert any(path.is_relative_to(folder) for path in SOURCES), folder
    missing = [entry for path in SOURCES for entry in _missing(path)]
    assert sorted(entry.split(": ")[1] for entry in missing) == NOT_SHIPPED, missing


@pytest.mark.parametrize("package", ["mlx_beam", "mlx_beam_vision"])
def test_every_folder_with_code_is_a_package(package):
    """The check of the layers reads packages only, and goes into none below a
    folder that is not one."""
    root = PACKAGES[package]
    folders = {
        folder
        for path in root.rglob("*.py")
        for folder in path.parents
        if folder.is_relative_to(root)
    }
    gaps = [f for f in sorted(folders) if not (f / "__init__.py").is_file()]
    assert [f for f in gaps if f not in NO_PACKAGE] == []


@pytest.mark.parametrize(
    "line, missing",
    [
        ("from mlx_beam.api import chat", []),
        ("from mlx_beam.api.chat import build_prompt", []),
        ("import mlx_beam.engine.thinking", []),
        ("from mlx_beam.api.chat import gone", ["mlx_beam.api.chat.gone"]),
        ("def f():\n    from mlx_beam.gone import x", ["mlx_beam.gone.x"]),
        ("import mlx_beam.gone", ["mlx_beam.gone"]),
        ("from numpy import gone", []),
        ("from . import x", ["no parent"]),
        ("import_module('mlx_beam.api.chat')", []),
        ("importlib.import_module('mlx_beam.gone')", ["mlx_beam.gone"]),
        ("importlib.import_module(f'mlx_beam.{name}')", []),
    ],
)
def test_an_import_of_nothing_is_found(line, missing, tmp_path, monkeypatch):
    monkeypatch.setitem(globals(), "ROOT", tmp_path)
    path = tmp_path / "tool.py"
    path.write_text(line, "utf-8")
    assert [entry.split(": ")[1] for entry in _missing(path)] == missing


def test_a_folder_that_only_a_cache_is_left_in_is_no_module(tmp_path, monkeypatch):
    monkeypatch.setitem(PACKAGES, "mlx_beam", tmp_path)
    (tmp_path / "old" / "__pycache__").mkdir(parents=True)
    (tmp_path / "old" / "__pycache__" / "a.cpython-314.pyc").touch()
    assert _file_of("mlx_beam.old") is None
    (tmp_path / "old" / "a.py").touch()
    assert _file_of("mlx_beam.old") == tmp_path / "old"


def test_shared_code_uses_only_the_lookups_of_the_families():
    """The contract of import-linter sees an import of a recipe, not a recipe
    read from the package as an attribute."""
    used = {
        (path.relative_to(ROOT).as_posix(), node.attr)
        for path in (ROOT / "mlx_beam").rglob("*.py")
        for node in ast.walk(ast.parse(path.read_text()))
        if isinstance(node, ast.Attribute)
        and isinstance(node.value, ast.Name)
        and node.value.id == "families"
    }
    assert used and {name for _, name in used} <= set(families.__all__), used

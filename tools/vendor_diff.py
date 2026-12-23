#!/usr/bin/env python3
"""Compare the vendored parts under mlx_beam/_vendor with their upstream.

    tools/vendor_diff.py                 diff every part against its pin
    tools/vendor_diff.py --part mlx-lm   one part
    tools/vendor_diff.py --clock         also report how far a git upstream moved
    tools/vendor_diff.py --clock --max-days 30 --max-commits 20
                                         exit 2 when a pin is older than that, or
                                         upstream changed the vendored files that
                                         often since (the weekly clock job)
    tools/vendor_diff.py --part mlx-lm --export DIR
                                         write upstream at the pin to DIR as the
                                         vendored tree carries it, no diff

A part is pinned to a git commit (repo + commit, with an include list or a
dest-to-upstream file map). Exit status 1 when a file differs that
tools/vendor.toml does not list as modified, when a listed file is missing or
identical, or when the vendored tree carries files that are neither upstream's
nor listed as local.

A part may declare `rewrite` rules (regular expressions, matched per line in
every Python file). The vendored tree carries upstream's text with the rules
applied, and the comparison applies them to upstream's text first: a line
that differs only by a rule is no difference.

Before any diff, the inventory is checked without network: every directory
under a _vendor/ tree is a part, every part carries a LICENSE and the files
it lists as local, and the nearest VENDORED.md has its section (``## <part>``,
or for a package-level file one mention of each vendored directory). Adapted
code of our own (``[adapted.<source>]``) is not diffed: its files and license
text are there, and VENDORED.md lists each file. Exit status 1 on a gap.
    tools/vendor_diff.py --inventory      only that check
"""

import argparse
import difflib
import re
import subprocess
import sys
import tempfile
import time
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CONFIG = ROOT / "tools" / "vendor.toml"


def git(*args, cwd=None):
    return subprocess.run(
        ["git", *args], cwd=cwd, check=True, capture_output=True, text=True
    ).stdout


def checkout(repo, commit, into):
    git("init", "-q", into)
    git("remote", "add", "origin", repo, cwd=into)
    git("fetch", "-q", "--depth", "1", "origin", commit, cwd=into)
    git("checkout", "-q", "FETCH_HEAD", cwd=into)


def upstream_files(src, include):
    for entry in include:
        p = src / entry
        if p.is_dir():
            for f in sorted(p.rglob("*")):
                if f.is_file() and "__pycache__" not in f.parts:
                    yield f.relative_to(src)
        elif p.is_file():
            yield p.relative_to(src)
        else:
            raise SystemExit(f"{entry}: not in upstream at the pin")


def fetch_upstream(part, tmp):
    """Materialise the upstream at its pin; returns {dest rel path: upstream file}."""
    checkout(part["repo"], part["commit"], tmp)
    src = Path(tmp) / part["upstream_subdir"]
    if "files" in part:
        return {Path(d): src / u for d, u in part["files"].items()}
    return {rel: src / rel for rel in upstream_files(src, part["include"])}


def rewritten(part, rel, data):
    """Upstream's bytes of one file as the vendored tree carries them."""
    rules = part.get("rewrite")
    if not rules or Path(rel).suffix != ".py":
        return data
    text = data.decode()
    for rule in rules:
        text = re.sub(rule["pattern"], rule["replacement"], text, flags=re.M)
    return text.encode()


def export_part(part, into):
    with tempfile.TemporaryDirectory() as tmp:
        for rel, src in sorted(fetch_upstream(part, tmp).items()):
            out = Path(into) / rel
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(rewritten(part, rel, src.read_bytes()))


def clock_paths(part, upstream, tmp):
    """The paths a re-vendoring takes from: the include entries, so that a
    commit which only adds a file under one of them counts."""
    if "include" in part:
        return [f"{part['upstream_subdir']}/{entry}" for entry in part["include"]]
    return [str(f.relative_to(tmp)) for f in upstream.values()]


def clock(name, part, upstream, tmp):
    """How far a git upstream moved since the pin: days since the pinned
    commit, and commits since it that touched the vendored files (the
    ones that would land in a re-vendoring) - not every commit upstream."""
    head = git("ls-remote", part["repo"], "HEAD").split()[0]
    git("fetch", "-q", "--depth", "200", "origin", head, cwd=tmp)
    pinned_at = int(git("log", "-1", "--format=%ct", part["commit"], cwd=tmp).strip())
    days = (time.time() - pinned_at) / 86400
    paths = clock_paths(part, upstream, tmp)
    touched = git(
        "rev-list", "--count", f"{part['commit']}..{head}", "--", *paths, cwd=tmp
    ).strip()
    print(
        f"{name}: pin {days:.0f} days old; upstream HEAD {head[:12]}, "
        f"{touched} commits since the pin touched the vendored files "
        "(history capped at 200)"
    )
    return days, int(touched)


def diff_part(name, part, tick, limits):
    dest = ROOT / part["dest"]
    with tempfile.TemporaryDirectory() as tmp:
        upstream = fetch_upstream(part, tmp)
        expected = set(upstream)
        listed = set(map(Path, part["modified"]))
        ours = set(map(Path, part["local"]))
        present = {
            f.relative_to(dest)
            for f in dest.rglob("*")
            if f.is_file() and "__pycache__" not in f.parts
        }
        errors = []
        changed = []
        theirs = {}
        for rel in sorted(expected):
            here = dest / rel
            if not here.exists():
                errors.append(f"missing: {rel}")
                continue
            theirs[rel] = rewritten(part, rel, upstream[rel].read_bytes())
            if theirs[rel] != here.read_bytes():
                changed.append(rel)
                if rel not in listed:
                    errors.append(f"changed but not listed as modified: {rel}")
        for rel in sorted(listed - set(changed)):
            errors.append(f"listed as modified but identical to upstream: {rel}")
        for rel in sorted(present - expected - ours):
            errors.append(f"not upstream's and not listed as local: {rel}")
        print(
            f"{name} @ {part['commit'][:12]}: {len(expected)} upstream files, "
            f"{len(changed)} modified, {len(ours)} local"
        )
        for rel in changed:
            a = theirs[rel].decode().splitlines(keepends=True)
            b = (dest / rel).read_text().splitlines(keepends=True)
            sys.stdout.writelines(
                difflib.unified_diff(a, b, f"upstream/{rel}", f"vendored/{rel}", n=2)
            )
        stale = False
        if tick:
            days, touched = clock(name, part, upstream, tmp)
            max_days, max_commits = limits
            if max_days is not None and days > max_days:
                print(f"STALE {name}: pin older than {max_days} days")
                stale = True
            if max_commits is not None and touched > max_commits:
                print(
                    f"STALE {name}: more than {max_commits} upstream commits on the vendored files"
                )
                stale = True
        for e in errors:
            print(f"ERROR {name}: {e}")
        return not errors, stale


VENDOR_TREES = [
    ROOT / "mlx_beam" / "_vendor",
    ROOT / "packages" / "mlx-beam-vision" / "mlx_beam_vision" / "_vendor",
]


def nearest_doc(dest):
    for d in [dest, *dest.parents]:
        if (d / "VENDORED.md").exists():
            return d / "VENDORED.md"
    return None


def folders(tree: Path) -> list[Path]:
    """The folders that hold a file. What git ignores does not count: it stays
    behind when git removes a folder."""

    def is_ignored(file: Path) -> bool:
        return "__pycache__" in file.parts or file.name == ".DS_Store"

    return [
        d
        for d in sorted(tree.iterdir())
        if any(f.is_file() and not is_ignored(f) for f in d.rglob("*"))
    ]


def adapted_gaps(adapted: dict) -> list[str]:
    """Adapted code without its file, its license text or its row in
    VENDORED.md, and a row without its entry."""
    section = (ROOT / "VENDORED.md").read_text().partition("\n## Adapted code\n")[2]
    rows = re.findall(r"^\| `([^`]+)` \|", section.partition("\n## ")[0], re.M)
    problems = []
    for name, entry in adapted.items():
        for file in entry["files"]:
            if not (ROOT / file).is_file():
                problems.append(f"{name}: no file {file}")
            if file not in rows:
                problems.append(f"{name}: {file} not listed in VENDORED.md")
        license_text = ROOT / entry["license"]
        if not license_text.is_file() or not license_text.read_text().strip():
            problems.append(f"{name}: no license text {entry['license']}")
    files = {file for entry in adapted.values() for file in entry["files"]}
    return problems + [
        f"{file}: listed in VENDORED.md, but not in tools/vendor.toml"
        for file in rows
        if file not in files
    ]


def inventory(parts: dict, adapted: dict) -> list[str]:
    """What is not accounted for: a vendored tree without a part, a part
    without its license file, a file it lists as local or its place in
    VENDORED.md, and the gaps of the adapted code."""
    dests = {ROOT / p["dest"] for p in parts.values()}
    problems = []
    for tree in VENDOR_TREES:
        for d in folders(tree):
            if d not in dests:
                problems.append(f"{d.relative_to(ROOT)}: no part in tools/vendor.toml")
    for name, part in parts.items():
        dest = ROOT / part["dest"]
        if not (dest / "LICENSE").is_file():
            problems.append(f"{name}: no LICENSE under {part['dest']}")
        for file in part["local"]:
            if not (dest / file).is_file():
                problems.append(f"{name}: listed as local but not there: {file}")
        doc = nearest_doc(dest)
        if doc is None:
            problems.append(f"{name}: no VENDORED.md above {part['dest']}")
            continue
        text = doc.read_text()
        if doc.parent == ROOT:
            if f"\n## {name}\n" not in text:
                problems.append(f"{name}: no '## {name}' section in VENDORED.md")
            continue
        for sub in folders(dest):
            if f"`{sub.name}`" not in text:
                problems.append(
                    f"{name}: {sub.name}/ not mentioned in {doc.relative_to(ROOT)}"
                )
    return problems + adapted_gaps(adapted)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--part")
    ap.add_argument("--inventory", action="store_true", help="only the inventory check")
    ap.add_argument("--export", metavar="DIR", help="with --part: write, do not diff")
    ap.add_argument("--clock", action="store_true")
    ap.add_argument("--max-days", type=float, help="with --clock: exit 2 past this age")
    ap.add_argument(
        "--max-commits", type=int, help="with --clock: exit 2 past this many changes"
    )
    args = ap.parse_args()
    config = tomllib.loads(CONFIG.read_text())
    parts = config["parts"]
    gaps = inventory(parts, config["adapted"])
    for gap in gaps:
        print(f"ERROR inventory: {gap}")
    if gaps:
        sys.exit(1)
    if args.inventory:
        return
    if args.export:
        if not args.part:
            ap.error("--export needs --part")
        export_part(parts[args.part], args.export)
        return
    if args.part:
        parts = {args.part: parts[args.part]}
    limits = (args.max_days, args.max_commits)
    results = [diff_part(n, p, args.clock, limits) for n, p in parts.items()]
    if not all(ok for ok, _ in results):
        sys.exit(1)
    sys.exit(2 if any(stale for _, stale in results) else 0)


if __name__ == "__main__":
    main()

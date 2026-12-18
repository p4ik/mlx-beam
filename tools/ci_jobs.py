"""Which CI jobs a pull request needs, from the paths it changes.

Reads the changed paths, one per line, from stdin and writes `lint=`,
`tests=` and `build=` with `true` or `false` for `$GITHUB_OUTPUT`. A change
to the documentation alone skips them, unless the job reads a changed file;
`--all` (main) runs every job.
"""

from __future__ import annotations

import sys

SITE = "docs/site/"
TEMPLATE = ".github/PULL_REQUEST_TEMPLATE.md"
CONFIGURATION_PAGE = "docs/site/src/pages/configuration.md"
# The hooks of lint read these wherever they are (.pre-commit-config.yaml).
LINTED = (".py", ".pyi", ".ipynb")
# lint compares VENDORED.md with the vendored parts and the configuration
# page with the serve parser.
LINT_READS = {"VENDORED.md", CONFIGURATION_PAGE}
# A test of the CLI runs the check of the configuration page.
TESTS_READ = {CONFIGURATION_PAGE}
# The sdist holds them, VENDORED.md is a license file, and the README is the
# package's description.
BUILD_READS = {"README.md", "CHANGELOG.md", "VENDORED.md"}


def is_documentation(path: str) -> bool:
    """The site, Markdown at the root, the pull request template; never a
    file lint reads by its type."""
    if path.endswith(LINTED):
        return False
    root_markdown = "/" not in path and path.endswith(".md")
    return path.startswith(SITE) or root_markdown or path == TEMPLATE


def jobs(paths: list[str]) -> dict[str, bool]:
    """The jobs that run for `paths`. No path (an empty diff) runs them all."""
    code = not paths or not all(is_documentation(p) for p in paths)
    return {
        "lint": code or bool(LINT_READS & set(paths)),
        "tests": code or bool(TESTS_READ & set(paths)),
        "build": code or bool(BUILD_READS & set(paths)),
    }


def main(argv: list[str]) -> int:
    if argv[1:] == ["--all"]:
        needed = jobs([])
    elif len(argv) == 1:
        needed = jobs([line for line in sys.stdin.read().splitlines() if line])
    else:
        print("usage: ci_jobs.py [--all] < changed-paths", file=sys.stderr)
        return 2
    for job, run in needed.items():
        print(f"{job}={'true' if run else 'false'}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))

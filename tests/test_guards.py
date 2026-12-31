"""The two repository guards: commit identities and the private denylist."""

import ast
import importlib.util
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

TOOLS = Path(__file__).resolve().parents[1] / "tools"
WORKFLOWS = TOOLS.parent / ".github" / "workflows"
# The pull request events that bring a new head; a required check runs on each.
HEAD_EVENTS = {"opened", "synchronize", "reopened"}
PULL_REQUEST_EVENTS = ("pull_request", "pull_request_target")


def _load(name):
    spec = importlib.util.spec_from_file_location(name, TOOLS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


identity = _load("check_identity")
content = _load("check_content")
ci_jobs = _load("ci_jobs")


def test_only_noreply_identities_pass():
    ok = [
        "p4ik <78314794+p4ik@users.noreply.github.com>",
        "GitHub <noreply@github.com>",
        "dependabot[bot] <49699333+dependabot[bot]@users.noreply.github.com>",
    ]
    assert identity.check(ok) == []
    assert identity.check(["someone <someone@example.com>"]) == [
        "someone <someone@example.com>"
    ]
    assert identity.check(["x <a@users.noreply.github.com.evil.org>"])
    msg = "fix\n\nSigned-off-by: Someone <someone@example.com>\n"
    assert identity.SIGNOFF.findall(msg) == ["Someone <someone@example.com>"]


def test_dependabots_sign_off_passes_only_on_its_own_commits():
    bot = identity.DEPENDABOT
    gh = "GitHub <noreply@github.com>"
    me = "p4ik <1+p4ik@users.noreply.github.com>"
    signoff = "bump\n\nSigned-off-by: dependabot[bot] <support@github.com>\n"
    assert identity.check(identity.commit_identities(bot, gh, signoff)) == []
    assert identity.check(identity.commit_identities(me, gh, signoff))
    other = "bump\n\nSigned-off-by: dependabot[bot] <someone@example.com>\n"
    assert identity.check(identity.commit_identities(bot, gh, other))
    coauthor = "bump\n\nCo-authored-by: dependabot[bot] <support@github.com>\n"
    assert identity.check(identity.commit_identities(bot, gh, coauthor))


def test_patterns_come_from_the_environment_or_a_file_outside_the_tree(
    tmp_path, monkeypatch
):
    monkeypatch.delenv("LEAK_PATTERNS", raising=False)
    monkeypatch.setenv("MLX_BEAM_DENYLIST", str(tmp_path / "missing"))
    assert content.load_patterns() is None
    (tmp_path / "list").write_text("# comment\n\nsecret\\d+\n")
    monkeypatch.setenv("MLX_BEAM_DENYLIST", str(tmp_path / "list"))
    [p] = content.load_patterns()
    assert p.search("SECRET42")
    monkeypatch.setenv("LEAK_PATTERNS", "")
    assert content.load_patterns() == []  # configured, nothing on it


def test_files_are_reported_by_place_and_count_never_by_content(tmp_path, capsys):
    patterns = [content.re.compile("forbidden", content.re.I)]
    clean = tmp_path / "clean.txt"
    clean.write_text("nothing here\n")
    dirty = tmp_path / "dirty.txt"
    dirty.write_text("Forbidden once, forbidden twice\n")
    named = tmp_path / "forbidden.txt"
    named.write_text("")
    found, unread = content.scan_files([str(clean), str(dirty), str(named)], patterns)
    assert found == [(str(dirty), 2), ("a path", 1)] and unread == []


def test_a_file_that_cannot_be_read_keeps_the_matches_of_the_others(
    tmp_path, monkeypatch, capsys
):
    monkeypatch.setenv("LEAK_PATTERNS", "forbidden")
    dirty = tmp_path / "dirty.txt"
    dirty.write_text("forbidden\n")
    later = tmp_path / "later.txt"
    later.write_text("forbidden\n")
    missing = tmp_path / "missing.txt"
    assert content.main(["check_content.py", str(dirty), str(missing), str(later)]) == 2
    err = capsys.readouterr().err
    assert f"1 match(es) in {dirty}" in err and f"cannot read {missing}" in err
    assert f"1 match(es) in {later}" in err


@pytest.mark.parametrize("unread", ["missing", "unreadable"])
@pytest.mark.parametrize("name", ["text", "forbidden-text"])
def test_a_file_that_cannot_be_read_fails_the_check(
    tmp_path, monkeypatch, capsys, unread, name
):
    # A file that was not read was not checked: the step must not pass.
    monkeypatch.setenv("LEAK_PATTERNS", "forbidden")
    path = tmp_path / name
    if unread == "unreadable":
        path.write_text("forbidden\n")
        path.chmod(0)
    try:
        assert content.main(["check_content.py", str(path)]) == 2
    finally:
        if path.exists():
            path.chmod(0o600)
    err = capsys.readouterr().err
    # A path with a hit is not shown, as for a file that was read.
    if "forbidden" in name:
        assert "cannot read a path" in err and "forbidden" not in err
    else:
        assert f"cannot read {path}" in err


def test_no_denylist_fails_unless_told_otherwise(tmp_path, monkeypatch):
    monkeypatch.delenv("LEAK_PATTERNS", raising=False)
    monkeypatch.setenv("MLX_BEAM_DENYLIST", str(tmp_path / "missing"))
    monkeypatch.delenv("LEAK_PATTERNS_REQUIRED", raising=False)
    assert content.main(["check_content.py", str(tmp_path)]) == 1
    monkeypatch.setenv("LEAK_PATTERNS_REQUIRED", "0")
    assert content.main(["check_content.py", str(tmp_path)]) == 0


def _git(cwd, *args):
    return subprocess.run(
        ["git", *args], cwd=cwd, capture_output=True, text=True, check=True
    ).stdout.strip()


@pytest.fixture
def repo(tmp_path):
    _git(tmp_path, "init", "-q", "-b", "main")
    _git(tmp_path, "config", "user.name", "p4ik")
    _git(tmp_path, "config", "user.email", "1+p4ik@users.noreply.github.com")
    (tmp_path / "a.txt").write_text("hello\n")
    _git(tmp_path, "add", "a.txt")
    _git(tmp_path, "commit", "-q", "-m", "init")
    return tmp_path


def test_a_range_catches_a_word_added_and_removed_again(repo, monkeypatch):
    monkeypatch.setenv("LEAK_PATTERNS", "forbidden")
    base = _git(repo, "rev-parse", "HEAD")
    (repo / "b.txt").write_text("forbidden\n")
    _git(repo, "add", "b.txt")
    _git(repo, "commit", "-q", "-m", "add")
    _git(repo, "rm", "-q", "b.txt")
    _git(repo, "commit", "-q", "-m", "remove again")
    head = _git(repo, "rev-parse", "HEAD")
    monkeypatch.chdir(repo)
    found = content.scan_range(f"{base}..{head}", content.load_patterns())
    assert len(found) == 1 and found[0][1] == 1  # the commit that added it
    assert found[0][0].startswith("commit ")


def test_a_range_catches_the_message_and_the_tree(repo, monkeypatch):
    monkeypatch.setenv("LEAK_PATTERNS", "forbidden")
    base = _git(repo, "rev-parse", "HEAD")
    (repo / "c.txt").write_text("clean\n")
    _git(repo, "add", "c.txt")
    _git(repo, "commit", "-q", "-m", "mention the forbidden word")
    head = _git(repo, "rev-parse", "HEAD")
    monkeypatch.chdir(repo)
    found = content.scan_range(f"{base}..{head}", content.load_patterns())
    assert [n for _, n in found] == [1]
    (repo / "a.txt").write_text("forbidden in the tree now\n")
    _git(repo, "commit", "-q", "-am", "edit")
    head2 = _git(repo, "rev-parse", "HEAD")
    found = content.scan_range(f"{head}..{head2}", content.load_patterns())
    assert [n for _, n in found] == [1, 1]  # the commit's addition, the tree
    assert found[1][0] == "a.txt"


def test_a_first_push_scans_the_whole_history(repo, monkeypatch):
    monkeypatch.setenv("LEAK_PATTERNS", "forbidden")
    (repo / "b.txt").write_text("forbidden\n")
    _git(repo, "add", "b.txt")
    _git(repo, "commit", "-q", "-m", "add")
    _git(repo, "rm", "-q", "b.txt")
    _git(repo, "commit", "-q", "-m", "remove again")
    head = _git(repo, "rev-parse", "HEAD")
    monkeypatch.chdir(repo)
    # The head commit alone is clean; the import brings the older commit too.
    found = content.scan_range(f"{'0' * 40}..{head}", content.load_patterns())
    assert [n for _, n in found] == [1] and found[0][0].startswith("commit ")


def test_the_tools_run_as_scripts(repo, monkeypatch):
    monkeypatch.setenv("LEAK_PATTERNS", "forbidden")
    head = _git(repo, "rev-parse", "HEAD")
    r = subprocess.run(
        [
            sys.executable,
            str(TOOLS / "check_content.py"),
            "--range",
            f"{head}~0..{head}",
        ],
        cwd=repo,
        capture_output=True,
        text=True,
    )
    assert r.returncode == 0, r.stderr
    (repo / "a.txt").write_text("forbidden\n")
    r = subprocess.run(
        [sys.executable, str(TOOLS / "check_content.py"), "a.txt"],
        cwd=repo,
        capture_output=True,
        text=True,
    )
    assert r.returncode == 1
    assert "forbidden" not in r.stderr and "a.txt" in r.stderr


def _annotations(node):
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        a = node.args
        every = a.posonlyargs + a.args + a.kwonlyargs + [a.vararg, a.kwarg]
        return [x.annotation for x in every if x and x.annotation] + (
            [node.returns] if node.returns else []
        )
    return [node.annotation] if isinstance(node, ast.AnnAssign) else []


@pytest.mark.parametrize("name", ["check_identity", "check_content", "ci_jobs"])
def test_the_tools_load_under_python_3_9(name):
    # The hooks call a system python3, which is 3.9 on some machines; there
    # a `X | Y` annotation is evaluated at definition time and fails.
    tree = ast.parse((TOOLS / f"{name}.py").read_text("utf-8"), feature_version=(3, 9))
    postponed = any(
        isinstance(n, ast.ImportFrom)
        and n.module == "__future__"
        and any(a.name == "annotations" for a in n.names)
        for n in tree.body
    )
    unions = [
        b
        for node in ast.walk(tree)
        for a in _annotations(node)
        for b in ast.walk(a)
        if isinstance(b, ast.BinOp) and isinstance(b.op, ast.BitOr)
    ]
    assert postponed or not unions


def test_identity_range_with_a_zero_base_checks_the_whole_history(repo, monkeypatch):
    _git(
        repo,
        "-c",
        "user.email=someone@example.com",
        "commit",
        "-q",
        "--allow-empty",
        "-m",
        "older commit, foreign address",
    )
    _git(repo, "commit", "-q", "--allow-empty", "-m", "head commit, clean")
    head = _git(repo, "rev-parse", "HEAD")
    r = subprocess.run(
        [
            sys.executable,
            str(TOOLS / "check_identity.py"),
            "--range",
            f"{'0' * 40}..{head}",
        ],
        cwd=repo,
        capture_output=True,
        text=True,
    )
    # author and committer of the older commit: two identities, never shown
    assert r.returncode == 1 and "2 identit" in r.stderr
    assert "example.com" not in r.stderr


def _workflow_paths():
    return sorted(p for p in WORKFLOWS.iterdir() if p.suffix in {".yml", ".yaml"})


def _pull_request_triggers(workflow):
    """The pull request events of a workflow, each with its settings."""
    # YAML 1.1 reads the key `on` as True.
    triggers = workflow.get(True, workflow.get("on")) or {}
    if isinstance(triggers, str):
        triggers = [triggers]
    if isinstance(triggers, list):
        triggers = dict.fromkeys(triggers)
    return {e: triggers[e] or {} for e in PULL_REQUEST_EVENTS if e in triggers}


def _types(settings):
    types = settings.get("types", HEAD_EVENTS)
    return {types} if isinstance(types, str) else set(types)


def test_an_edited_pull_request_text_runs_the_text_check_alone():
    # A run replaces the results of its workflow on the head, so an edit must
    # not run a commit check or a test; the text check is required on every head.
    checks = {}
    for path in _workflow_paths():
        workflow = yaml.safe_load(path.read_text("utf-8"))
        triggers = _pull_request_triggers(workflow)
        types = set().union(*map(_types, triggers.values()))
        for job_id, job in workflow["jobs"].items():
            name = job.get("name", job_id)
            checks.setdefault(name, []).append((types, triggers, job))
    on_edit = {
        name for name, runs in checks.items() if any("edited" in r[0] for r in runs)
    }
    assert on_edit == {"pr-text"}
    [(types, triggers, job)] = checks["pr-text"]
    assert HEAD_EVENTS <= types
    # A filter stops the required check; a skipped or ignored failure passes it.
    assert all(set(settings) <= {"types"} for settings in triggers.values())
    for part in [job, *job["steps"]]:
        assert not {"if", "continue-on-error"} & set(part)


# Every value of the github context a workflow reads. The pull request's
# text must reach no step: the runner writes the env of a step to the log,
# and an expression in a command runs the text as shell code.
GITHUB_VALUES = {
    "github.actor",
    "github.event.before",
    "github.event.pull_request.base.sha",
    "github.event.pull_request.head.repo.full_name",
    "github.event.pull_request.head.sha",
    "github.event.pull_request.number",
    "github.event.pull_request.user.login",
    "github.event_name",
    "github.ref",
    "github.ref_type",
    "github.repository",
    "github.sha",
    "github.token",
}


def _wrapped(text):
    """What each `${{ }}` in a string holds."""
    found = []
    start = text.find("${{")
    while start != -1:
        at, quoted = start + 3, False
        # As the runner: `}}` ends an expression only outside a string.
        while at < len(text) and (quoted or not text.startswith("}}", at)):
            quoted ^= text[at] == "'"
            at += 1
        found.append(text[start + 3 : at])
        start = text.find("${{", at)
    return found


def _expressions(workflow_text):
    """Each expression of a workflow, read from the strings as YAML decodes
    them (quotes and escapes resolved): what `${{ }}` holds and each `if`."""
    found = []
    stack = [yaml.safe_load(workflow_text)]
    while stack:
        node = stack.pop()
        if isinstance(node, dict):
            stack += [*node.keys(), *node.values()]
            if isinstance(node.get("if"), str) and "${{" not in node["if"]:
                found.append(node["if"])
        elif isinstance(node, list):
            stack += node
        elif isinstance(node, str):
            found += _wrapped(node)
    return found


def _github_values(expression):
    """The github context values an expression reads, as dotted names in
    lower case: the runner reads names in any case and in index form."""
    # Left to right, so that a bracket in a string opens no index.
    code = re.sub(
        r"\[\s*'((?:[^']|'')*)'\s*\]|'(?:[^']|'')*'",
        lambda m: "''" if m[1] is None else "." + m[1],
        expression,
    )
    names = re.findall(r"(?<![\w.])github(?:\s*\.\s*[A-Za-z_][\w-]*)*", code, re.I)
    return {re.sub(r"\s", "", name).lower() for name in names}


def test_no_workflow_hands_the_pull_request_text_to_a_step():
    for path in _workflow_paths():
        text = path.read_text("utf-8")
        values = set().union(*map(_github_values, _expressions(text)))
        assert values <= GITHUB_VALUES, (path.name, values - GITHUB_VALUES)


@pytest.mark.parametrize(
    "expression",
    [
        "github.event.pull_request.title",
        "github['event']['pull_request']['body']",
        "GitHub.Event.Pull_Request.Title",
        "toJSON(github)",
        "github.event.changes.title.from",
        "github . event . pull_request . body",
        "format('{{t}} {0}', github.event.pull_request.title)",
        "contains('[', github.event.pull_request.title) || contains(github.sha, ']')",
    ],
)
def test_the_github_values_are_read_in_every_form(expression):
    workflow = f"jobs:\n  a:\n    steps:\n      - run: |\n          echo ${{{{ {expression} }}}}\n"
    values = set().union(*map(_github_values, _expressions(workflow)))
    assert not values <= GITHUB_VALUES


@pytest.mark.parametrize(
    "step",
    [
        "run: 'echo ${{ format(''{{t}} {0}'', github.event.pull_request.title) }}'",
        'run: "echo \\x24{{ github.event.pull_request.title }}"',
        'run: "echo ${{ g\\x69thub.event.pull_request.body }}"',
        'run: "echo ${{ git\\\n          hub.event.pull_request.title }}"',
        "if: \"\\x24{{ github.event.pull_request.title != '' }}\"\n        run: echo",
    ],
    ids=[
        "single-quoted",
        "escaped-dollar",
        "escaped-name",
        "folded-name",
        "escaped-if",
    ],
)
def test_the_github_values_are_read_from_every_form_of_a_string(step):
    workflow = f"jobs:\n  a:\n    steps:\n      - {step}\n"
    values = set().union(*map(_github_values, _expressions(workflow)))
    assert not values <= GITHUB_VALUES


def _run_the_pr_text_step(
    tmp_path, pull_request, head="owner/repo", actor="someone", patterns="forbidden"
):
    """The pr-text step on a fake event, run as the runner runs it."""
    workflow = yaml.safe_load((WORKFLOWS / "pr-text.yml").read_text("utf-8"))
    [step] = [s for s in workflow["jobs"]["pr-text"]["steps"] if "run" in s]
    # The runner fills in the expressions before the shell starts.
    values = {
        "github.event.pull_request.head.repo.full_name": head,
        "github.repository": "owner/repo",
        "github.actor": actor,
    }
    script = tmp_path / "step.sh"
    script.write_text(_filled(step["run"], values), "utf-8")
    event = tmp_path / "event.json"
    event.write_text(json.dumps({"pull_request": pull_request}), "utf-8")
    env = {
        "PATH": os.environ["PATH"],
        "HOME": str(tmp_path),
        "GITHUB_EVENT_PATH": str(event),
        "RUNNER_TEMP": str(tmp_path),
        # A secret the run does not get comes as an empty string.
        "LEAK_PATTERNS": patterns,
    }
    # The shell of a step without `shell:` (bash -e {0}).
    return subprocess.run(
        ["bash", "-e", str(script)],
        cwd=TOOLS.parent,
        env=env,
        capture_output=True,
        text=True,
    )


@pytest.mark.parametrize(
    "pull_request, code",
    [
        ({"title": "a forbidden title", "body": None}, 1),
        ({"title": "fix", "body": "line\r\nForbidden\r\n"}, 1),
        ({"title": "fix", "body": None}, 0),
        ({"title": "fix", "body": "what changed\r\n"}, 0),
    ],
    ids=["title", "body", "no-body", "clean-body"],
)
def test_the_text_check_reads_title_and_body_from_the_event(
    tmp_path, pull_request, code
):
    r = _run_the_pr_text_step(tmp_path, pull_request)
    assert r.returncode == code, r.stderr
    assert "forbidden" not in (r.stdout + r.stderr).lower()
    if code:
        assert "1 match(es) in " in r.stderr and "pull-request-text" in r.stderr


@pytest.mark.parametrize(
    "head, actor, code",
    [
        ("owner/repo", "someone", 1),
        ("fork/repo", "someone", 0),
        ("owner/repo", "dependabot[bot]", 0),
    ],
    ids=["own", "fork", "dependabot"],
)
def test_the_text_check_without_a_list_fails_only_for_this_repository(
    tmp_path, head, actor, code
):
    # Fork and Dependabot runs get no secret and pass with a notice.
    pull_request = {"title": "a forbidden title", "body": None}
    r = _run_the_pr_text_step(tmp_path, pull_request, head, actor, patterns="")
    assert r.returncode == code, r.stderr
    assert "no denylist configured" in r.stderr


@pytest.mark.parametrize(
    "paths, lint, tests, build",
    [
        (
            ["docs/site/package.json", "docs/site/package-lock.json"],
            False,
            False,
            False,
        ),
        (["AGENTS.md", ".github/PULL_REQUEST_TEMPLATE.md"], False, False, False),
        (["VENDORED.md"], True, False, True),
        (["docs/site/src/pages/configuration.md"], True, True, False),
        (["README.md"], False, False, True),
        (["CHANGELOG.md"], False, False, True),
        (["docs/site/index.md", "mlx_beam/cli.py"], True, True, True),
        (["packages/mlx-beam-vision/README.md"], True, True, True),
        (["docs/notes.md"], True, True, True),
        (["pyproject.toml"], True, True, True),
        ([".github/workflows/ci.yml"], True, True, True),
        ([".github/dependabot.yml"], True, True, True),
        (["LICENSE"], True, True, True),
        (["tools/ci_jobs.py"], True, True, True),
        (["tests/test_guards.py"], True, True, True),
        ([".pre-commit-config.yaml"], True, True, True),
        (["docs/site/scripts/gen.py"], True, True, True),
        ([], True, True, True),
    ],
    ids=[
        "site",
        "root-markdown",
        "vendored",
        "configuration-page",
        "readme",
        "changelog",
        "with-code",
        "a-package-s-markdown",
        "docs-beside-the-site",
        "project-file",
        "workflow",
        "github-config",
        "root-file",
        "tool",
        "test",
        "hook-config",
        "python-in-the-site",
        "no-path",
    ],
)
def test_documentation_alone_skips_lint_tests_and_build(paths, lint, tests, build):
    assert ci_jobs.jobs(paths) == {"lint": lint, "tests": tests, "build": build}


def test_the_job_list_reads_paths_and_writes_outputs(tmp_path):
    def run(*args, paths=""):
        return subprocess.run(
            [sys.executable, str(TOOLS / "ci_jobs.py"), *args],
            input=paths,
            capture_output=True,
            text=True,
        )

    docs = run(paths="README.md\nAGENTS.md\n")
    assert docs.returncode == 0
    assert docs.stdout.splitlines() == ["lint=false", "tests=false", "build=true"]
    assert run("--all").stdout.splitlines() == ["lint=true", "tests=true", "build=true"]
    assert run("--other").returncode == 2


# The events on which every job of ci.yml runs.
ON_PR_OR_MAIN = "github.event_name == 'pull_request' || github.ref == 'refs/heads/main'"


@pytest.mark.parametrize(
    "job, output",
    [("lint", "lint"), ("test-linux-part", "tests"), ("build", "build")],
)
def test_a_job_skips_only_on_a_result_of_the_changes_job(job, output):
    # A skipped job passes a required check: a failed or missing result of
    # `changes` must run the job, not skip it.
    jobs = yaml.safe_load((WORKFLOWS / "ci.yml").read_text("utf-8"))["jobs"]
    condition = " ".join(jobs[job]["if"].split())
    assert jobs[job]["needs"] == "changes"
    assert condition == (
        f"!cancelled() && ({ON_PR_OR_MAIN})"
        f" && needs.changes.outputs.{output} != 'false'"
    )
    assert jobs["changes"]["outputs"][output] == (
        "${{ steps.jobs.outputs." + output + " }}"
    )


def test_a_matrix_job_reports_its_checks_and_skips_only_its_steps():
    # A job skipped as a whole reports one check without the matrix values,
    # and the required checks name each value: the matrix must run.
    jobs = yaml.safe_load((WORKFLOWS / "ci.yml").read_text("utf-8"))["jobs"]
    job = jobs["test-apple-silicon"]
    # The required checks on main name these values.
    assert job["strategy"]["matrix"] == {"python": ["3.12", "3.14"]}
    condition = " ".join(job["if"].split())
    assert condition == f"!cancelled() && ({ON_PR_OR_MAIN})"
    assert job["needs"] == "changes"
    assert all(step.get("if") == "env.RUNS == 'true'" for step in job["steps"])


def test_a_red_job_of_a_matrix_does_not_cancel_the_others():
    jobs = yaml.safe_load((WORKFLOWS / "ci.yml").read_text("utf-8"))["jobs"]
    matrices = {
        name: job["strategy"] for name, job in jobs.items() if "strategy" in job
    }
    assert matrices.keys() == {"test-apple-silicon", "test-linux-part"}
    assert all(strategy["fail-fast"] is False for strategy in matrices.values())


def _told(expression, values):
    """What the expression of a workflow gives, for the operators ci.yml uses."""
    code = " ".join(expression.split())
    assert code.startswith("${{ ") and code.endswith(" }}")
    code = code[4:-3].replace("&&", "and").replace("||", "or")
    for name, value in values.items():
        code = code.replace(name, repr(value))
    return eval(code, {"format": lambda form, *args: form.format(*args)})


@pytest.mark.parametrize("tests", ["true", "false", ""], ids=["code", "docs", "none"])
@pytest.mark.parametrize("event", ["pull_request", "push"])
def test_a_pull_request_takes_one_mac_and_main_runs_every_python(event, tests):
    # No result of `changes` runs the tests, and skipped steps need no Mac.
    jobs = yaml.safe_load((WORKFLOWS / "ci.yml").read_text("utf-8"))["jobs"]
    job = jobs["test-apple-silicon"]
    pythons = job["strategy"]["matrix"]["python"]
    newest = max(pythons, key=lambda version: [int(n) for n in version.split(".")])
    for python in pythons:
        values = {
            "needs.changes.outputs.tests": tests,
            "github.event_name": event,
            "matrix.python": python,
        }
        runs = tests != "false" and (event == "push" or python == newest)
        assert _told(job["env"]["RUNS"], values) is runs, python
        runner = "macos-15" if runs else "ubuntu-latest"
        assert _told(job["runs-on"], values) == runner, python


@pytest.mark.parametrize(
    ("event", "ref", "is_run"),
    [
        ("pull_request", "refs/pull/1/merge", True),
        ("push", "refs/heads/main", True),
        ("push", "refs/heads/fix/a", False),
    ],
)
def test_the_linux_check_has_its_name_only_where_it_runs(event, ref, is_run):
    # Both runs of a branch report on the same commit, and the check of the pull
    # request does not exist until its parts are done.
    jobs = yaml.safe_load((WORKFLOWS / "ci.yml").read_text("utf-8"))["jobs"]
    values = {"github.event_name": event, "github.ref": ref}
    name = _told(jobs["test-linux"]["name"], values)
    assert (name == "test-linux") is is_run


# What `needs.<job>.result` can be.
RESULTS = ("success", "failure", "cancelled", "skipped")


@pytest.mark.parametrize("tests", ["true", "false", ""], ids=["code", "docs", "none"])
@pytest.mark.parametrize("parts", RESULTS)
@pytest.mark.parametrize("changes", RESULTS)
def test_the_linux_check_is_green_only_when_every_part_passed(changes, parts, tests):
    jobs = yaml.safe_load((WORKFLOWS / "ci.yml").read_text("utf-8"))["jobs"]
    job = jobs["test-linux"]
    assert job["needs"] == ["changes", "test-linux-part"]
    # A skipped job passes the check. Without always() this one would be skipped
    # behind a part that failed and in a run that was cancelled.
    assert " ".join(job["if"].split()) == f"always() && ({ON_PR_OR_MAIN})"
    [step] = job["steps"]
    values = {
        "needs.changes.result": changes,
        "needs.changes.outputs.tests": tests,
        "needs.test-linux-part.result": parts,
    }
    passed = _told(step["env"]["PASSED"], values)
    is_untested = parts == "skipped" and tests == "false"
    assert passed is (changes == "success" and (parts == "success" or is_untested))
    # The runner writes a boolean in lower case.
    env = {"PATH": os.environ["PATH"], "PASSED": str(passed).lower()}
    ended = subprocess.run(["bash", "-e", "-c", step["run"]], env=env)
    assert (ended.returncode == 0) is passed
    for name in ("test-linux", "test-linux-part"):
        assert "continue-on-error" not in str(jobs[name]), name


def test_each_test_runs_in_one_part_of_the_linux_job(tmp_path):
    jobs = yaml.safe_load((WORKFLOWS / "ci.yml").read_text("utf-8"))["jobs"]
    job = jobs["test-linux-part"]
    [step] = [step for step in job["steps"] if "pytest" in step.get("run", "")]
    parts = job["strategy"]["matrix"]["part"]
    conftest = Path(__file__).with_name("conftest.py").read_text("utf-8")
    (tmp_path / "conftest.py").write_text(conftest, "utf-8")
    # The set has another order in each process, and one has a test more.
    (tmp_path / "test_many.py").write_text(
        "import os, pytest\n"
        "more = '0' * (os.environ['PYTHONHASHSEED'] == '2')\n"
        "@pytest.mark.parametrize('letter', set('abcdefghijk' + more))\n"
        "def test_a_letter(letter): pass\n",
        "utf-8",
    )

    def collected(part, told=None):
        values = {"matrix.part": str(part), "strategy.job-total": str(len(parts))}
        told = told or _filled(step["env"]["TESTS_PART"], values)
        ended = subprocess.run(
            [sys.executable, "-m", "pytest", "-q", "--collect-only", "."],
            cwd=tmp_path,
            env={**os.environ, "TESTS_PART": told, "PYTHONHASHSEED": str(part)},
            capture_output=True,
            text=True,
        )
        names = re.findall(r"^test_many\.py::.*", ended.stdout, flags=re.M)
        return names, ended.returncode

    ran = [collected(part) for part in parts]
    assert all(names and code == 0 for names, code in ran)
    letters = [name[-2] for names, _ in ran for name in names if name[-2] != "0"]
    assert sorted(letters) == list("abcdefghijk")
    # A part that is none ends in an error, not in a run without tests.
    for told in (None, "2", "a/3", "0/3"):
        _, code = collected(len(parts) + 1, told)
        assert code == pytest.ExitCode.USAGE_ERROR, told


def test_the_macs_of_main_have_one_queue_and_pull_requests_do_not_wait_in_it():
    jobs = yaml.safe_load((WORKFLOWS / "ci.yml").read_text("utf-8"))["jobs"]
    concurrency = jobs["test-apple-silicon"]["concurrency"]
    # A run that began ends: with many merges main would never have a result.
    assert concurrency["cancel-in-progress"] is False

    def group(ref, sha, python):
        values = {"github.ref": ref, "github.sha": sha, "matrix.python": python}
        return _told(concurrency["group"], values)

    main = "refs/heads/main"
    assert group(main, "a", "3.12") == group(main, "b", "3.12")
    others = [
        group(ref, sha, python)
        for ref, sha in [
            (main, "a"),
            ("refs/pull/1/merge", "c"),
            ("refs/pull/2/merge", "d"),
        ]
        for python in ("3.12", "3.14")
    ]
    assert len(set(others)) == 6


def _filled(text, values):
    """A text of a workflow with its expressions replaced by their values."""
    return re.sub(r"\$\{\{\s*(.+?)\s*\}\}", lambda m: values[m[1]], text)


def _run_the_changes_step(tmp_path, cwd, event, base="", head=""):
    """The outputs the changes step writes, run as the runner runs it."""
    jobs = yaml.safe_load((WORKFLOWS / "ci.yml").read_text("utf-8"))["jobs"]
    [step] = [s for s in jobs["changes"]["steps"] if s.get("id") == "jobs"]
    values = {
        "github.event_name": event,
        "github.event.pull_request.base.sha": base,
        "github.event.pull_request.head.sha": head,
    }
    script = tmp_path / "step.sh"
    script.write_text(_filled(step["run"], values), "utf-8")
    output = tmp_path / "output"
    env = {
        "PATH": os.environ["PATH"],
        "RUNNER_TEMP": str(tmp_path),
        "GITHUB_OUTPUT": str(output),
    }
    subprocess.run(["bash", "-e", str(script)], cwd=cwd, env=env, check=True)
    return output.read_text().splitlines()


def test_a_push_to_main_runs_every_job(tmp_path):
    outputs = _run_the_changes_step(tmp_path, TOOLS.parent, "push")
    assert outputs == ["lint=true", "tests=true", "build=true"]


def test_a_documentation_diff_skips_the_jobs_in_the_step(tmp_path):
    (tmp_path / "tools").mkdir()
    (tmp_path / "tools" / "ci_jobs.py").write_text((TOOLS / "ci_jobs.py").read_text())
    (tmp_path / "AGENTS.md").write_text("a\n")
    commit = ["-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm"]
    for args in (["init", "-q", "-b", "main"], ["add", "."], [*commit, "base"]):
        _git(tmp_path, *args)
    base = _git(tmp_path, "rev-parse", "HEAD")
    _git(tmp_path, "checkout", "-qb", "branch")
    (tmp_path / "AGENTS.md").write_text("b\n")
    _git(tmp_path, *commit[:-1], "-qam", "docs")
    head = _git(tmp_path, "rev-parse", "HEAD")
    _git(tmp_path, "checkout", "-q", "main")
    _git(tmp_path, *commit[:-2], "merge", "-q", "--no-ff", "--no-edit", "branch")
    outputs = _run_the_changes_step(tmp_path, tmp_path, "pull_request", base, head)
    assert outputs == ["lint=false", "tests=false", "build=false"]


def test_a_change_the_merge_carries_into_the_code_runs_the_tests(tmp_path):
    # The base moved a file out of the site after the branch began; the
    # merge carries the branch's change to where the file is now.
    (tmp_path / "tools").mkdir()
    (tmp_path / "tools" / "ci_jobs.py").write_text((TOOLS / "ci_jobs.py").read_text())
    (tmp_path / "docs" / "site").mkdir(parents=True)
    (tmp_path / "docs" / "site" / "part.txt").write_text("x = 1\ny = 2\nz = 3\n")
    commit = ["-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm"]
    for args in (["init", "-q", "-b", "main"], ["add", "."], [*commit, "base"]):
        _git(tmp_path, *args)
    _git(tmp_path, "checkout", "-qb", "branch")
    (tmp_path / "docs" / "site" / "part.txt").write_text("x = 1\ny = 4\nz = 3\n")
    _git(tmp_path, *commit[:-1], "-qam", "change")
    head = _git(tmp_path, "rev-parse", "HEAD")
    _git(tmp_path, "checkout", "-q", "main")
    (tmp_path / "mlx_beam").mkdir()
    _git(tmp_path, "mv", "docs/site/part.txt", "mlx_beam/part.txt")
    _git(tmp_path, *commit, "move")
    base = _git(tmp_path, "rev-parse", "HEAD")
    _git(tmp_path, *commit[:-2], "merge", "-q", "--no-edit", "branch")
    assert "y = 4" in (tmp_path / "mlx_beam" / "part.txt").read_text()
    outputs = _run_the_changes_step(tmp_path, tmp_path, "pull_request", base, head)
    assert "tests=true" in outputs


def test_a_base_that_moved_on_after_the_event_counts_only_the_merge(tmp_path):
    # The event names the base at its last push; the merge sits on a newer
    # base whose own changes are not the pull request's.
    (tmp_path / "tools").mkdir()
    (tmp_path / "tools" / "ci_jobs.py").write_text((TOOLS / "ci_jobs.py").read_text())
    (tmp_path / "CONTRIBUTING.md").write_text("a\n")
    commit = ["-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm"]
    for args in (["init", "-q", "-b", "main"], ["add", "."], [*commit, "base"]):
        _git(tmp_path, *args)
    event_base = _git(tmp_path, "rev-parse", "HEAD")
    _git(tmp_path, "checkout", "-qb", "branch")
    (tmp_path / "CONTRIBUTING.md").write_text("b\n")
    _git(tmp_path, *commit[:-1], "-qam", "docs")
    head = _git(tmp_path, "rev-parse", "HEAD")
    _git(tmp_path, "checkout", "-q", "main")
    (tmp_path / "mlx_beam").mkdir()
    (tmp_path / "mlx_beam" / "part.py").write_text("x = 1\n")
    _git(tmp_path, "add", ".")
    _git(tmp_path, *commit, "code")
    _git(tmp_path, *commit[:-2], "merge", "-q", "--no-edit", "branch")
    outputs = _run_the_changes_step(
        tmp_path, tmp_path, "pull_request", event_base, head
    )
    assert outputs == ["lint=false", "tests=false", "build=false"]


@pytest.mark.parametrize(
    "checkout", ["merge", "head", "parents-swapped", "no-head-in-the-event"]
)
def test_a_failed_step_skips_no_job(tmp_path, checkout):
    # A checkout that is not the merge of the head, or a helper that fails:
    # the step writes no result, so the jobs that need it run.
    (tmp_path / "tools").mkdir()
    helper = (TOOLS / "ci_jobs.py").read_text()
    if checkout == "merge":
        helper = "raise SystemExit(1)\n"
    (tmp_path / "tools" / "ci_jobs.py").write_text(helper)
    (tmp_path / "AGENTS.md").write_text("a\n")
    commit = ["-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm"]
    for args in (["init", "-q", "-b", "main"], ["add", "."], [*commit, "base"]):
        _git(tmp_path, *args)
    _git(tmp_path, "checkout", "-qb", "branch")
    (tmp_path / "AGENTS.md").write_text("b\n")
    _git(tmp_path, *commit[:-1], "-qam", "docs")
    head = _git(tmp_path, "rev-parse", "HEAD")
    _git(tmp_path, "checkout", "-q", "main")
    (tmp_path / "README.md").write_text("c\n")
    _git(tmp_path, "add", ".")
    _git(tmp_path, *commit, "main moves")
    _git(tmp_path, "checkout", "-q", "branch")
    if checkout != "head":
        swapped = checkout == "parents-swapped"
        target, other = ("branch", "main") if swapped else ("main", "branch")
        _git(tmp_path, "checkout", "-q", target)
        _git(tmp_path, *commit[:-2], "merge", "-q", "--no-ff", "--no-edit", other)
    if checkout == "no-head-in-the-event":
        head = ""
    with pytest.raises(subprocess.CalledProcessError):
        _run_the_changes_step(tmp_path, tmp_path, "pull_request", "", head)
    output = tmp_path / "output"
    assert not output.exists() or "false" not in output.read_text()


def test_a_file_moved_out_of_the_code_runs_the_tests(tmp_path):
    # The step lists the path a moved file had, not only where it went.
    (tmp_path / "tools").mkdir()
    (tmp_path / "tools" / "ci_jobs.py").write_text((TOOLS / "ci_jobs.py").read_text())
    (tmp_path / "mlx_beam").mkdir()
    (tmp_path / "mlx_beam" / "part.txt").write_text("x = 1\n")
    for args in (
        ["init", "-q"],
        ["add", "."],
        ["-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "base"],
    ):
        _git(tmp_path, *args)
    base = _git(tmp_path, "rev-parse", "HEAD")
    _git(tmp_path, "checkout", "-qb", "branch")
    (tmp_path / "docs" / "site").mkdir(parents=True)
    _git(tmp_path, "mv", "mlx_beam/part.txt", "docs/site/part.txt")
    _git(tmp_path, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "move")
    head = _git(tmp_path, "rev-parse", "HEAD")
    _git(tmp_path, "checkout", "-q", "-")
    _git(
        tmp_path,
        "-c",
        "user.name=t",
        "-c",
        "user.email=t@t",
        "merge",
        "-q",
        "--no-ff",
        "--no-edit",
        "branch",
    )
    outputs = _run_the_changes_step(tmp_path, tmp_path, "pull_request", base, head)
    assert "tests=true" in outputs


def test_the_guard_jobs_and_the_site_run_on_every_change():
    jobs = yaml.safe_load((WORKFLOWS / "ci.yml").read_text("utf-8"))["jobs"]
    for job in ("identity", "content", "site"):
        assert "needs" not in jobs[job], job
    assert "if" not in jobs["identity"] and "if" not in jobs["content"]
    assert jobs["site"]["if"] == ON_PR_OR_MAIN


def _site(size, group="site", ecosystem="npm_and_yarn", directory="/docs/site"):
    """An updated package as dependabot/fetch-metadata describes it."""
    kind = size and f"version-update:semver-{size}"
    place = {"packageEcosystem": ecosystem, "directory": directory}
    return {"updateType": kind, "dependencyGroup": group, **place}


@pytest.mark.parametrize("is_on", [False, True], ids=["new", "is to merge itself"])
@pytest.mark.parametrize(
    ("updates", "actor", "is_merged"),
    [
        ([_site("patch")], "dependabot[bot]", True),
        ([_site("minor"), _site("patch")], "dependabot[bot]", True),
        ([_site("patch", "site-security")], "dependabot[bot]", True),
        # Somebody else pushed to the branch.
        ([_site("patch")], "p4ik", False),
        ([_site("major")], "dependabot[bot]", False),
        ([_site("patch"), _site("major")], "dependabot[bot]", False),
        ([_site("")], "dependabot[bot]", False),
        # Without a group it can have become a major since it says so.
        ([_site("patch", "")], "dependabot[bot]", False),
        ([_site("patch", "other")], "dependabot[bot]", False),
        ([_site("patch", directory="/")], "dependabot[bot]", False),
        ([_site("patch", ecosystem="github_actions")], "dependabot[bot]", False),
        ([], "dependabot[bot]", False),
        # The action failed, for example at a commit that is not signed.
        (None, "dependabot[bot]", False),
    ],
)
def test_only_small_updates_of_the_site_merge_themselves(
    updates, actor, is_merged, is_on, tmp_path
):
    told, gh = tmp_path / "told", tmp_path / "gh"
    pull = json.dumps({"autoMergeRequest": {} if is_on else None})
    # One line for each call, its words apart by a tab; the filter comes last.
    gh.write_text(
        f"#!/bin/sh\nprintf '%s\\t' \"$@\" >> '{told}'; echo >> '{told}'\n"
        f'[ "$2" = view ] || exit 0\nfor filter; do :; done\n'
        f"echo '{pull}' | jq -r \"$filter\"\n",
        "utf-8",
    )
    gh.chmod(0o755)
    workflow = yaml.safe_load((WORKFLOWS / "dependabot-merge.yml").read_text("utf-8"))
    env = {
        "PATH": f"{tmp_path}:{os.environ['PATH']}",
        "ACTOR": actor,
        "UPDATES": "" if updates is None else json.dumps(updates),
        "GITHUB_REPOSITORY": "a/b",
        "NAMES": "astro, $(touch x) `touch x`",
        "NUMBER": "7",
        "HEAD": "abc",
    }
    script = workflow["jobs"]["merge"]["steps"][-1]["run"]
    subprocess.run(["bash", "-e", "-c", script], env=env, cwd=tmp_path, check=True)
    assert not (tmp_path / "x").exists()
    calls = [line.split("\t")[:-1] for line in told.read_text("utf-8").splitlines()]
    this = ["7", "--repo", "a/b"]
    if is_merged:
        [words] = calls
        assert words[:7] == ["pr", "merge", *this, "--auto", "--squash"]
        assert words[words.index("--match-head-commit") + 1] == "abc"
        assert words[words.index("--subject") + 1].endswith(" site (#7)")
        assert words[words.index("--body") + 1].startswith(f"Bumps {env['NAMES']} in")
    else:
        assert calls[0][:5] == ["pr", "view", *this]
        assert calls[1:] == (
            [["pr", "merge", *this, "--disable-auto"]] if is_on else []
        )


def test_the_job_that_merges_runs_no_code_of_a_pull_request():
    workflow = yaml.safe_load((WORKFLOWS / "dependabot-merge.yml").read_text("utf-8"))
    assert workflow["permissions"] == {} and workflow["jobs"].keys() == {"merge"}
    job = workflow["jobs"]["merge"]
    assert job["permissions"] == {"contents": "write", "pull-requests": "write"}
    # `on` is a boolean in YAML 1.1. pull_request_target would run with secrets.
    assert workflow[True].keys() == {"pull_request"}
    assert workflow[True]["pull_request"]["paths"] == ["docs/site/**"]
    assert workflow[True]["pull_request"]["branches"] == ["main"]
    for author in ("dependabot[bot]", "p4ik"):
        values = {"github.event.pull_request.user.login": author}
        is_run = _told("${{ " + job["if"] + " }}", values)
        assert is_run is (author == "dependabot[bot]")
    # The action has no settings: one of them turns off its check of the commit.
    updates, merge = job["steps"]
    assert updates.keys() == {"id", "uses"}
    assert (
        merge.keys() == {"name", "if", "env", "run"} and merge["if"] == "!cancelled()"
    )
    assert re.fullmatch(r"dependabot/fetch-metadata@[0-9a-f]{40}", updates["uses"])
    assert merge["env"] == {
        "GH_TOKEN": "${{ github.token }}",
        "ACTOR": "${{ github.actor }}",
        "UPDATES": "${{ steps.updates.outputs.updated-dependencies-json }}",
        "NAMES": "${{ steps.updates.outputs.dependency-names }}",
        "NUMBER": "${{ github.event.pull_request.number }}",
        "HEAD": "${{ github.event.pull_request.head.sha }}",
    }
    assert updates["id"] == "updates"
    assert workflow["concurrency"]["cancel-in-progress"] is True
    [number] = _wrapped(workflow["concurrency"]["group"])
    assert number.strip() == "github.event.pull_request.number"


def test_what_merges_itself_has_no_major_and_reaches_the_site():
    config = yaml.safe_load((WORKFLOWS.parent / "dependabot.yml").read_text("utf-8"))
    [site] = [u for u in config["updates"] if u["directory"] == "/docs/site"]
    assert site["groups"].keys() == {"site", "site-security"}
    for group in site["groups"].values():
        assert group["update-types"] == ["minor", "patch"]
    # What a workflow merges starts no other one.
    pages = yaml.safe_load((WORKFLOWS / "pages.yml").read_text("utf-8"))
    assert "schedule" in pages[True]


def test_the_job_that_builds_the_site_cannot_deploy():
    # It runs the code of npm packages, and small updates of them merge themselves.
    pages = yaml.safe_load((WORKFLOWS / "pages.yml").read_text("utf-8"))
    assert pages["permissions"] == {"contents": "read"}
    assert "permissions" not in pages["jobs"]["build"]
    rights = {"pages": "write", "id-token": "write"}
    assert pages["jobs"]["deploy"]["permissions"] == rights

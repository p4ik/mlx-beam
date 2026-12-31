# Releasing mlx-beam

For maintainers: versions, tags and releases. The rules for every change are
in [AGENTS.md](AGENTS.md) and [CONTRIBUTING.md](CONTRIBUTING.md).

## Versions and tags

- An untagged commit counts towards the release it is heading for: after
  `v0.1.0a4` the tree is `0.1.0a5.devN`, after `v0.1.0rc1` `0.1.0rc2.devN`,
  after `v0.1.0` `0.1.1.devN`; N = commits since the tag (before any tag:
  `0.1.0.devN`). No local `+g<hash>` label: PyPI refuses local versions, and
  `.dev` builds are published.
- Pre-releases are PEP 440 (`0.1.0a5.dev3`, `0.1.0a5`, `0.1.0rc1`). Tags are
  set by hand, for `a`, `b`, `rc` and finals; the tag publishes to PyPI and
  creates the GitHub release. A `.dev` goes to PyPI only through a manual
  workflow dispatch, when a lab test needs to pin it: while the project has
  no final release, installers resolve to the newest pre-release, `.dev`
  included, so nothing goes there unasked. A burnt release number is never
  reused.

- The commit that gets the tag has a green CI run on `main`, with every Python version
  on the Mac: a pull request runs there on the newest alone. A run on `main` that a
  later merge replaced in the queue is cancelled and says nothing. A push to a
  `release-0.y` branch runs no tests: there the last pull request has to be green, with
  the newest Python on the Mac, and the tag itself runs the tests on 3.12.

## Patch releases

- `release-0.y` is the long-lived branch for patch releases of an older
  minor (created from the tag `v0.y.0` when needed; fixes arrive by PR). A fix
  for a released minor lives on `release-0.y`.

## Changelog at a tag

- The last pull request before a tag turns `[Unreleased]` into
  `[<version>] - <date>`, ends the section with the `Full Changelog` link from
  the previous tag to the new one, and opens a new `[Unreleased]` above; the
  release workflow refuses a tag whose section is missing.

## The `dev` release

- The rolling `dev` GitHub release follows `main`: a merge by hand starts a
  build, which replaces the release if its commit is still the newest on `main`.
  An update of the site that merges itself starts none; the next merge by hand
  takes it in. The title has the built version and the date, the notes are the
  `[Unreleased]` section of the changelog. It is a download, never something an
  installer picks up by itself.

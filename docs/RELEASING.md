# Releasing

Releases are cut from `main` by pushing a tag. `.github/workflows/release.yml` does
the rest: it builds the sdist and the wheel, checks them (`scripts/check_dist.py`,
`twine check`), installs the wheel in a clean Python 3.11 environment and runs
`atrox --version`, then attaches the files to a GitHub release (notes taken from the
tag's section of `CHANGELOG.md`) and publishes them to PyPI through Trusted
Publishing. No API token is stored anywhere.

## One-time setup (maintainer)

1. **PyPI project and trusted publisher.** Sign in to PyPI and add a *pending*
   trusted publisher (Account settings → Publishing → Add a new pending publisher;
   it creates the project on the first upload), or, once the project exists, add it
   under the project's Settings → Publishing:

   | Field | Value |
   |---|---|
   | PyPI project name | `atrox` |
   | Owner | `se4thvin` |
   | Repository name | `Atrox` |
   | Workflow name | `release.yml` |
   | Environment name | `pypi` |

   If the name `atrox` is taken on PyPI, choose another distribution name, change
   `name` in `pyproject.toml` and the URL in the `pypi` job, and keep the import
   name and the command `atrox`.

2. **GitHub environment.** In the repository: Settings → Environments → New
   environment `pypi`. Add yourself as a *required reviewer*, so every publish
   waits for an explicit approval, and restrict it to tags matching `v*`.

3. Optionally, try it first against TestPyPI: register the same trusted publisher
   on test.pypi.org and add `repository-url: https://test.pypi.org/legacy/` to the
   publish step on a branch.

## Each release

1. Make sure `main` is green and up to date.
2. Set the version in `pyproject.toml` (`version = "X.Y.Z"`) and run `uv lock`.
3. In `CHANGELOG.md`, turn `## [X.Y.Z] - Unreleased` into `## [X.Y.Z] - YYYY-MM-DD`,
   and add a new empty `## [Unreleased]` section above it for later changes.
4. Check locally:

   ```bash
   uv build
   uv run python scripts/check_dist.py
   uv run python scripts/config_reference.py --check
   ```

5. Merge that change, then tag the merge commit and push the tag:

   ```bash
   git tag -a vX.Y.Z -m "ATROX X.Y.Z"
   git push origin vX.Y.Z
   ```

6. Approve the `pypi` environment when the workflow asks. A tag with a hyphen
   (`v0.2.0-rc1`) is marked as a pre-release on GitHub.

The build job refuses a tag that does not match the version in `pyproject.toml`, a
version without a section in `CHANGELOG.md`, and a section still marked
`Unreleased`; the GitHub release and the PyPI publish both depend on that job, and
the publish also waits for the GitHub release. Every action in the workflow is pinned
to a commit, and the release build uses no shared cache. Nothing checks that the tag
is on `main`: the `pypi` environment's required reviewer is that check. A failed publish can be re-run from
the Actions tab; PyPI never accepts the same file twice, so a broken release is
fixed with a new version, not by replacing files.

A manual run of the workflow (Actions → Release → Run workflow) only builds and
checks the distributions, whatever ref it is started on: releasing and publishing
happen for tag pushes alone.

"""Paths the policy cares about: files the host later runs, globs, real locations.

**Host-executed files.** Some files in a workspace are run or obeyed by tools on the
*host*, outside the sandbox, without anyone asking: git hooks and git config, editor
and IDE settings, CI workflows, ``.envrc``, MCP and agent configuration. A write to
one of them is a way out of the sandbox, so it always needs a person
(``docs/DESIGN.md`` section 9). :func:`host_executed` recognises them:

* anything under ``.git/`` (hooks, config, and every other internal file: nothing
  but git itself has a reason to write there), ``.vscode/``, ``.idea/``,
  ``.devcontainer/``, ``.husky/``, ``.circleci/``, ``.buildkite/``, ``.atrox/``,
  ``.claude/``, ``.codex/``, ``.cursor/``, ``.zed/``, ``.vs/``;
* ``.github/workflows/``, ``.github/actions/``, ``.gitea/workflows/``,
  ``.forgejo/workflows/``;
* the files ``.envrc``, ``.mcp.json``, ``.gitconfig``, ``.gitmodules``,
  ``.devcontainer.json``, ``.gitlab-ci.yml``, ``.travis.yml``, ``.drone.yml``,
  ``.woodpecker.yml``, ``bitbucket-pipelines.yml``, ``Jenkinsfile``,
  ``azure-pipelines.yml``, ``.pre-commit-config.yaml``, ``lefthook.yml``,
  ``.lefthook.yml``, ``mise.toml``, ``.mise.toml``;

at any depth (a nested repository counts). Names are compared the way a
case-insensitive host file system would: ignoring case, trailing dots and spaces,
NTFS stream suffixes (``.git::$INDEX_ALLOCATION``), the short name ``git~1`` and
zero-width characters; any other component that looks like a short name
(``VSCODE~1``) is treated as protected too, because what it stands for cannot be
known. Git configuration outside the workspace form counts as well (``git/config``
under any directory, ``gitconfig``), as do ``.curlrc`` and ``.wgetrc``. The list
covers what runs *implicitly*; a ``Makefile`` or
``package.json`` script the user runs on purpose is not on it.

**Real locations.** ``Tool.touches_paths`` is textual and does not see symbolic
links (``ln -s .git/hooks x`` then ``write x/pre-commit``). :class:`SandboxPathResolver`
asks the sandbox for the real location with the same command the file tools use
(GNU ``realpath -m``), so path rules are checked against where a write would land.
One limit remains and is accepted: a link swapped in between this check and the
tool's own write is not seen. In the container that gives a hijacked model nothing
its shell does not already give it; with the host backend the shell itself asks.
"""

import fnmatch
import re
from collections.abc import Iterator, Sequence
from pathlib import PurePosixPath
from typing import Final, Protocol

from atrox.core.errors import SandboxError
from atrox.sandbox.backend import ExecBackend

__all__ = [
    "SHORT_NAME",
    "PathResolver",
    "SandboxPathResolver",
    "glob_matches",
    "host_executed",
    "host_executed_in_text",
    "path_components",
    "path_suffix_match",
]

_PROTECTED_DIRS: Final[frozenset[str]] = frozenset(
    {
        ".git",
        ".vscode",
        ".idea",
        ".devcontainer",
        ".husky",
        ".circleci",
        ".atrox",
        ".claude",
        ".codex",
        ".cursor",
        ".zed",
        ".vs",
        ".buildkite",
    }
)
_PROTECTED_PAIRS: Final[frozenset[tuple[str, str]]] = frozenset(
    {
        ("git", "config"),
        (".github", "workflows"),
        (".github", "actions"),
        (".gitea", "workflows"),
        (".forgejo", "workflows"),
    }
)
_PROTECTED_FILES: Final[frozenset[str]] = frozenset(
    {
        ".envrc",
        ".mcp.json",
        ".gitconfig",
        ".gitmodules",
        ".gitlab-ci.yml",
        "jenkinsfile",
        "azure-pipelines.yml",
        ".pre-commit-config.yaml",
        "lefthook.yml",
        ".lefthook.yml",
        "mise.toml",
        ".mise.toml",
        ".devcontainer.json",
        ".travis.yml",
        "bitbucket-pipelines.yml",
        ".woodpecker.yml",
        ".drone.yml",
        "gitconfig",
        ".curlrc",
        ".wgetrc",
    }
)
# Sorted, so the name reported for a glob that fits several is always the same.
_PAIRS: Final[tuple[tuple[str, str], ...]] = tuple(sorted(_PROTECTED_PAIRS))
# Only the dot-directories: a directory merely called `git` is an ordinary one.
_PAIR_PARENTS: Final[tuple[str, ...]] = tuple(
    sorted({parent for parent, _ in _PAIRS if parent.startswith(".")})
)
_SINGLE_NAMES: Final[tuple[str, ...]] = tuple(sorted(_PROTECTED_DIRS | _PROTECTED_FILES))
_IGNORABLE: Final[re.Pattern[str]] = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2060-\u206f\ufeff]")
_SHORT_NAME: Final[re.Pattern[str]] = re.compile(r"^git~[0-9]+$")
_ANY_SHORT_NAME: Final[re.Pattern[str]] = re.compile(r"~[0-9]")
SHORT_NAME: Final[str] = "a Windows short name"
"""What :func:`host_executed` reports for a component such as ``VSCODE~1``: on a
host file system with 8.3 names it may open ``.vscode``, and which name it stands
for cannot be known from the text."""
_GLOB_CHARS: Final[frozenset[str]] = frozenset("*?[")
_TEXT_SPLIT: Final[re.Pattern[str]] = re.compile(r"""[\s=,:;"'()<>|&`@]+""")
_BRACES: Final[re.Pattern[str]] = re.compile(r"\{([^{}]*,[^{}]*)\}")
_MAX_BRACE_RESULTS: Final[int] = 64
_RESOLVE_TIMEOUT_S: Final[float] = 30.0


def path_components(path: str) -> tuple[str, ...]:
    """Split ``path`` into components, folding ``.`` and ``..`` textually.

    Each component is normalised for comparison (see the module docstring): lower
    case, no trailing dots or spaces, no NTFS stream suffix, ``git~1`` as ``.git``.
    """
    parts: list[str] = []
    for raw in path.replace("\\", "/").split("/"):
        if raw in ("", "."):
            continue
        if raw == "..":
            if parts:
                parts.pop()
            continue
        parts.append(_normal(raw))
    return tuple(parts)


def path_suffix_match(path: str, protected: tuple[tuple[str, ...], ...]) -> str | None:
    """Return the first of ``protected`` (component tuples) that ``path`` ends with.

    Used for files named at run time, such as the scripts hooks run: a path given
    as ``scripts/check.sh``, ``./scripts/check.sh`` or ``/workspace/scripts/check.sh``
    all end with ``("scripts", "check.sh")``.
    """
    parts = path_components(path)
    for candidate in protected:
        if candidate and len(parts) >= len(candidate) and parts[-len(candidate) :] == candidate:
            return "/".join(candidate)
    return None


def _normal(component: str) -> str:
    name = _IGNORABLE.sub("", component).split(":", 1)[0].lower().rstrip(" .")
    if _SHORT_NAME.match(name):
        return ".git"
    return name or component.lower()


def _could_be(component: str, name: str) -> bool:
    """Whether ``component`` (possibly a glob) can name ``name``."""
    if component == name:
        return True
    if not _GLOB_CHARS.intersection(component):
        return False
    # Only a glob that starts with a literal dot is taken to mean a protected name:
    # a shell glob does not match a leading dot otherwise, and treating every `*`
    # as "could be mise.toml" would make each `rm *` ask.
    if not (name.startswith(".") and component.startswith(".")):
        return False
    return fnmatch.fnmatchcase(name, component)


def host_executed(path: str, *, directories: bool = False, short_names: bool = True) -> str | None:
    """Return why ``path`` is a host-executed file, or ``None`` if it is not.

    Args:
        path: A path, relative or absolute; it may contain shell glob characters.
        directories: Also match a path that *is* one of the directories whose
            content is protected only in part (``.github``): moving or linking
            the directory itself reaches the protected files.
        short_names: Also match any component that looks like a Windows 8.3
            short name (``VSCODE~1``, ``WORKFL~1``). Callers turn it off for text
            where ``~1`` means something else (git revisions such as ``HEAD~1``).

    Returns:
        The matched name (``".git"``, ``".github/workflows"``, ``".envrc"``).
    """
    parts = path_components(path)
    if short_names and any(_ANY_SHORT_NAME.search(part) for part in parts):
        return SHORT_NAME
    for index, part in enumerate(parts):
        for name in _SINGLE_NAMES:
            if _could_be(part, name):
                return name
        for parent, child in _PAIRS:
            if not _could_be(part, parent):
                continue
            if index + 1 < len(parts) and _could_be(parts[index + 1], child):
                return f"{parent}/{child}"
    if directories and parts and any(_could_be(parts[-1], parent) for parent in _PAIR_PARENTS):
        return parts[-1]
    return None


def host_executed_in_text(text: str, *, short_names: bool = False) -> str | None:
    """Return the first host-executed path mentioned anywhere in ``text``, if any.

    ``text`` is one shell word or a piece of code (``open('.git/hooks/x', 'w')``,
    ``of=.envrc``, ``.git/{hooks,info}/x``): it is cut at quotes, brackets and
    ``=``/``,``/``:`` and every piece is checked as a path.
    """
    for expanded in _expand_braces(text):
        for piece in _TEXT_SPLIT.split(expanded):
            if not piece:
                continue
            found = host_executed(piece, directories=True, short_names=short_names)
            if found is not None:
                return found
    return None


def _expand_braces(text: str) -> Iterator[str]:
    """Yield ``text`` with ``{a,b}`` alternatives written out (bounded)."""
    queue = [text]
    produced = 0
    while queue and produced < _MAX_BRACE_RESULTS:
        item = queue.pop()
        match = _BRACES.search(item)
        if match is None:
            produced += 1
            yield item
            continue
        for option in match.group(1).split(","):
            queue.append(item[: match.start()] + option + item[match.end() :])
    # Whatever was not expanded is still checked as written.
    yield from queue


def glob_matches(pattern: str, path: str, *, ignore_case: bool = False) -> bool:
    """Whether the rule glob ``pattern`` matches the workspace-relative ``path``.

    ``*`` and ``?`` stay inside one path component, ``**`` crosses components
    (``**/x`` also matches ``x`` at the root, ``dir/**`` matches everything under
    ``dir``). A pattern without a slash matches the file name at any depth, as in
    ``.gitignore``. Unlike a shell glob, ``*`` does match a leading dot.
    """
    if ignore_case:
        pattern, path = pattern.lower(), path.lower()
    pattern = pattern.removeprefix("./")
    if "/" not in pattern:
        pattern = "**/" + pattern
    return re.fullmatch(_glob_regex(pattern.lstrip("/")), path.lstrip("/")) is not None


def _glob_regex(pattern: str) -> str:
    out: list[str] = []
    i = 0
    while i < len(pattern):
        if pattern.startswith("**/", i):
            out.append("(?:.*/)?")
            i += 3
        elif pattern.startswith("**", i):
            out.append(".*")
            i += 2
        elif pattern[i] == "*":
            out.append("[^/]*")
            i += 1
        elif pattern[i] == "?":
            out.append("[^/]")
            i += 1
        else:
            out.append(re.escape(pattern[i]))
            i += 1
    return "".join(out)


class PathResolver(Protocol):
    """Finds where workspace paths really are, following symbolic links."""

    async def resolve(self, paths: Sequence[str]) -> tuple[str | None, ...]:
        """Return the real location of each of ``paths``.

        Args:
            paths: Workspace-relative paths (as ``Tool.touches_paths`` gives them).

        Returns:
            For each path its real location relative to the real workspace root
            (``.`` for the root), or ``None`` if it lies outside the workspace or
            could not be resolved.
        """
        ...


class SandboxPathResolver:
    """Resolves paths in the sandbox with ``realpath -m``, like the file tools do."""

    def __init__(
        self,
        backend: ExecBackend,
        *,
        timeout_s: float = _RESOLVE_TIMEOUT_S,
    ) -> None:
        """Create the resolver.

        Args:
            backend: The sandbox the tools run in. Commands run in its default
                directory, the workspace root, as the file tools' do.
            timeout_s: Longest the one helper command may take.
        """
        self._backend: Final[ExecBackend] = backend
        self._timeout_s: Final[float] = timeout_s

    async def resolve(self, paths: Sequence[str]) -> tuple[str | None, ...]:
        """Resolve ``paths`` with one command; see :meth:`PathResolver.resolve`."""
        if not paths:
            return ()
        unknown: tuple[str | None, ...] = (None,) * len(paths)
        argv = ["realpath", "-z", "-m", "--", ".", *(f"./{path}" for path in paths)]
        try:
            result = await self._backend.run(argv, timeout_s=self._timeout_s)
        except SandboxError:
            return unknown
        fields = result.stdout.split(b"\0")
        if not result.ok or len(fields) != len(paths) + 2:
            return unknown
        real_root = PurePosixPath(fields[0].decode("utf-8", "surrogateescape"))
        resolved: list[str | None] = []
        for raw in fields[1:-1]:
            real = PurePosixPath(raw.decode("utf-8", "surrogateescape"))
            if real != real_root and real_root not in real.parents:
                resolved.append(None)
            else:
                resolved.append(str(real.relative_to(real_root)))
        return tuple(resolved)

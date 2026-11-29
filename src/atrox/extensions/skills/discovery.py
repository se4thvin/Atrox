"""Finding skills on disk: where to look, in which order, and who wins.

Skill directories are searched in these roots, highest precedence first::

    <project>/.agents/skills     the cross-client convention (Codex, opencode, ...)
    <project>/.claude/skills     Claude Code's location
    <project>/.atrox/skills      ATROX's own
    ~/.atrox/skills              (the ATROX home directory)
    ~/.agents/skills
    ~/.claude/skills
    plugin roots                 passed in by the plugin loader, in its order

A project skill overrides a user skill of the same name, the convention of the
standard's client guide; within a scope the first root in the list wins. Every
shadowed skill is reported as a warning. Plugin skills carry their plugin's
namespace (``<plugin>:<name>``, as in Claude Code), so they do not collide with
the others. A plugin root whose namespace is not a usable name is skipped.

Below a root, a directory holding a ``SKILL.md`` is a skill. Directories without
one are searched further (``MAX_SCAN_DEPTH`` levels, which covers layouts such as
``~/.claude/skills/synced/<skill>``); hidden directories and ``node_modules`` are
not entered, and at most ``MAX_DIRECTORIES_PER_ROOT`` directories are looked at.

Trust. Project skills are instructions written by whoever wrote the repository.
Like the restricted keys of a project's ``config.toml`` (``atrox.core.config``)
they are not applied until the caller passes ``project_trusted=True``: they are
parsed, returned in ``SkillCatalog.pending_trust`` so the front end can show them
and offer to trust the project, and neither listed to the model nor loadable. An
untrusted project skill does not shadow a user skill either. A project started in
the home directory makes the project roots and the user roots the same
directories; those are the user's and are loaded with the user's authority.

A project skill whose directory or ``SKILL.md`` is a link leading out of the
project is refused: discovery reads files on the host, and a repository must not
be able to point it at the user's other files. Links in the user's own roots are
followed (installing a skill by linking it is common).

Nothing here raises for a bad skill: every problem becomes a
:class:`~atrox.extensions.skills.model.SkillProblem`, and the result is the same
for the same files (roots in fixed order, directories sorted by name).
"""

import os
from collections.abc import Sequence
from pathlib import Path
from typing import Final

from atrox.extensions.skills.frontmatter import (
    SkillFileError,
    is_usable_name,
    parse_skill_file,
    read_skill_file,
    skill_fields,
)
from atrox.extensions.skills.model import (
    SKILL_FILE_NAME,
    PendingSkill,
    Skill,
    SkillCatalog,
    SkillProblem,
    SkillRoot,
    SkillScope,
)

__all__ = [
    "MAX_DIRECTORIES_PER_ROOT",
    "MAX_SCAN_DEPTH",
    "PROJECT_SKILL_DIRS",
    "USER_SKILL_DIRS",
    "default_skill_roots",
    "discover_plugin_skills",
    "discover_skills",
    "is_inside",
]

PROJECT_SKILL_DIRS: Final[tuple[str, ...]] = (".agents/skills", ".claude/skills", ".atrox/skills")
"""Skill roots below the project directory, highest precedence first."""
USER_SKILL_DIRS: Final[tuple[str, ...]] = (".agents/skills", ".claude/skills")
"""Skill roots below the home directory, after ``<atrox home>/skills``."""

MAX_SCAN_DEPTH: Final[int] = 3
"""How many directory levels below a root are searched for ``SKILL.md``."""
MAX_DIRECTORIES_PER_ROOT: Final[int] = 1000
"""Most directories looked at below one root."""

_SKIPPED_DIRECTORIES: Final[frozenset[str]] = frozenset({"node_modules", "__pycache__"})
_UNTRUSTED_REASON: Final[str] = (
    "project skill in a project that is not trusted; trust the project to load it"
)


def default_skill_roots(
    *,
    project_dir: Path | None,
    user_home: Path,
    atrox_home: Path | None = None,
    plugin_roots: Sequence[SkillRoot] = (),
) -> tuple[SkillRoot, ...]:
    """Return the skill roots in precedence order (see the module docstring).

    Args:
        project_dir: The project directory; ``None`` leaves the project roots out.
        user_home: The user's home directory.
        atrox_home: The ATROX home directory (``PathsConfig.home``); defaults to
            ``<user_home>/.atrox``.
        plugin_roots: Roots provided by plugins, appended in the order given.
    """
    home = atrox_home if atrox_home is not None else user_home / ".atrox"
    roots: list[SkillRoot] = []
    if project_dir is not None:
        roots.extend(
            SkillRoot(project_dir.joinpath(*name.split("/")), SkillScope.PROJECT, name)
            for name in PROJECT_SKILL_DIRS
        )
    roots.append(SkillRoot(home / "skills", SkillScope.USER, "~/.atrox/skills"))
    roots.extend(
        SkillRoot(user_home.joinpath(*name.split("/")), SkillScope.USER, f"~/{name}")
        for name in USER_SKILL_DIRS
    )
    roots.extend(plugin_roots)
    return tuple(roots)


def discover_skills(
    *,
    project_dir: Path | None,
    user_home: Path,
    atrox_home: Path | None = None,
    project_trusted: bool = False,
    plugin_roots: Sequence[SkillRoot] = (),
) -> SkillCatalog:
    """Find, parse and deduplicate the skills of a session.

    Reads the disk; call it once at session start (from a worker thread if the
    caller is async) and keep the result for the session.

    Args:
        project_dir: The project directory, or ``None`` when there is none.
        user_home: The user's home directory (tests pass a temporary one).
        atrox_home: The ATROX home directory; defaults to ``<user_home>/.atrox``.
        project_trusted: Whether the user has trusted this project. When false
            (the default), project skills are returned in ``pending_trust``.
        plugin_roots: Skill directories of installed plugins (the hook for the
            plugin loader); set ``SkillRoot.namespace`` to the plugin's name.

    Returns:
        The catalogue. Never raises for a bad skill, root or file.
    """
    roots = default_skill_roots(
        project_dir=project_dir,
        user_home=user_home,
        atrox_home=atrox_home,
        plugin_roots=plugin_roots,
    )
    return _discover(roots, project_dir, project_trusted=project_trusted)


def discover_plugin_skills(plugin_roots: Sequence[SkillRoot]) -> SkillCatalog:
    """Find the skills of plugin roots alone (what a plugin would add, for a summary).

    Same rules as :func:`discover_skills`, without the project and user roots.
    """
    return _discover(tuple(plugin_roots), None, project_trusted=False)


def _discover(
    roots: Sequence[SkillRoot], project_dir: Path | None, *, project_trusted: bool
) -> SkillCatalog:
    """Search ``roots`` in order (see the module docstring)."""
    project = _resolved(project_dir) if project_dir is not None else None
    user_owned = {_resolved(root.path) for root in roots if root.scope is not SkillScope.PROJECT}
    seen_roots: set[Path] = set()
    loaded: dict[str, Skill] = {}
    pending: dict[str, PendingSkill] = {}
    problems: list[SkillProblem] = []
    for root in roots:
        resolved_root = _resolved(root.path)
        if resolved_root in seen_roots:
            continue
        if root.scope is SkillScope.PROJECT and resolved_root in user_owned:
            continue  # the project is the home directory: the root is the user's
        seen_roots.add(resolved_root)
        if root.namespace is not None and not is_usable_name(root.namespace):
            problems.append(
                SkillProblem(
                    "",
                    root.label,
                    "the plugin's namespace is not a usable name; its skills were not loaded",
                )
            )
            continue
        for directory in _skill_directories(root.path):
            where = f"{root.label}/{directory.relative_to(root.path).as_posix()}"
            skill = _load(directory, root, where, project, problems)
            if skill is None:
                continue
            if root.scope is SkillScope.PROJECT and not project_trusted:
                pending.setdefault(skill.name, PendingSkill(skill, _UNTRUSTED_REASON))
                continue
            winner = loaded.setdefault(skill.name, skill)
            if winner is not skill:
                problems.append(
                    SkillProblem(
                        skill.name,
                        where,
                        f"shadowed by the skill of the same name in {winner.source} "
                        f"(directory {winner.directory.name})",
                    )
                )
    return SkillCatalog(
        skills=tuple(loaded[name] for name in sorted(loaded)),
        pending_trust=tuple(pending[name] for name in sorted(pending)),
        problems=tuple(problems),
        project_dir=project_dir,
    )


def is_inside(path: Path, directory: Path) -> bool:
    """Return whether ``path``, with links resolved, lies in ``directory`` (resolved)."""
    return _resolved(path).is_relative_to(directory)


def _load(
    directory: Path,
    root: SkillRoot,
    where: str,
    project: Path | None,
    problems: list[SkillProblem],
) -> Skill | None:
    """Parse one skill directory; record what is wrong with it in ``problems``."""
    skill_file = directory / SKILL_FILE_NAME
    if (
        root.scope is SkillScope.PROJECT
        and project is not None
        and not (is_inside(directory, project) and is_inside(skill_file, project))
    ):
        problems.append(
            SkillProblem(directory.name, where, "the skill is a link that leads out of the project")
        )
        return None
    try:
        parsed = parse_skill_file(read_skill_file(skill_file))
        fields = skill_fields(parsed.frontmatter, directory_name=directory.name)
    except SkillFileError as exc:
        problems.append(SkillProblem(directory.name, where, str(exc)))
        return None
    warnings = list(fields.warnings)
    if parsed.repaired:
        warnings.insert(0, "the frontmatter is not valid YAML; plain values were quoted to read it")
    name = fields.name if root.namespace is None else f"{root.namespace}:{fields.name}"
    problems.extend(SkillProblem(name, where, warning, skipped=False) for warning in warnings)
    return Skill(
        name=name,
        description=fields.description,
        directory=directory,
        scope=root.scope,
        source=root.label,
        license=fields.license,
        compatibility=fields.compatibility,
        metadata=fields.metadata,
        allowed_tools=fields.allowed_tools,
        model_invocable=fields.model_invocable,
    )


def _skill_directories(root: Path) -> list[Path]:
    """Return the skill directories below ``root``, in a fixed order."""
    found: list[Path] = []
    budget = MAX_DIRECTORIES_PER_ROOT
    level = [root]
    for _ in range(MAX_SCAN_DEPTH):
        deeper: list[Path] = []
        for parent in level:
            for child in _subdirectories(parent):
                if budget <= 0:
                    return found
                budget -= 1
                if _is_file(child / SKILL_FILE_NAME):
                    found.append(child)
                else:
                    deeper.append(child)
        level = deeper
    return found


def _subdirectories(directory: Path) -> list[Path]:
    try:
        with os.scandir(directory) as entries:
            names = sorted(
                entry.name
                for entry in entries
                if not entry.name.startswith(".")
                and entry.name not in _SKIPPED_DIRECTORIES
                and _entry_is_directory(entry)
            )
    except OSError:
        return []
    return [directory / name for name in names]


def _entry_is_directory(entry: "os.DirEntry[str]") -> bool:
    try:
        return entry.is_dir()
    except OSError:
        return False


def _is_file(path: Path) -> bool:
    try:
        return path.is_file()
    except OSError:
        return False


def _resolved(path: Path) -> Path:
    try:
        return path.resolve()
    except (OSError, RuntimeError):
        return path.absolute()

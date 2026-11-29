"""Agent Skills and ``AGENTS.md``: the session extension and ``atrox skills list``.

What a session gets from :func:`skills_extension` (``docs/DESIGN.md`` section 8):

* the **project instructions** (``AGENTS.md``, else ``CLAUDE.md``, else
  ``GEMINI.md``) in the prompt prefix. They are loaded for an untrusted project
  too: they are text for the model and cannot change a setting;
* the **skills list** (name and one line per skill) in the prompt prefix and the
  ``skill`` tool that loads a skill's instructions, when there is a skill.

Trust. Skills in the project's own directories (``.agents/skills``,
``.claude/skills``, ``.atrox/skills``) are used only when the user has trusted the
project (``atrox trust`` or ``--trust-project``). Otherwise they are held back
and the session says which (``skills.pending_trust``). The user's own skills
(``~/.atrox/skills``, ``~/.agents/skills``, ``~/.claude/skills``) always load, and
so do those of installed plugins (``<plugin>:<skill>``) while the plugin is as
approved.

Startup. The search reads the disk, so it runs in a worker thread and is bounded
twice: by the directory limits of ``atrox.extensions.skills.discovery`` and by
``skills.discovery_timeout_s``, after which the session starts without skills
(``skills.discovery_timeout``).
"""

import asyncio
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Final

from atrox.app.parts import Contribution, SessionParts, SkillsSummary
from atrox.app.pluginsctl import active_plugins, plugins_of
from atrox.extensions.instructions import ProjectInstructions, load_project_instructions
from atrox.extensions.plugins import ActivePlugins
from atrox.extensions.skills import SkillCatalog, SkillsListSlot, SkillTool, discover_skills

__all__ = [
    "INSTRUCTIONS_PROBLEM",
    "SKILLS_PENDING_TRUST",
    "SKILLS_PROBLEM",
    "SKILLS_TIMEOUT",
    "find_instructions",
    "find_skills",
    "skills_extension",
    "summarize_skills",
    "user_home",
]

SKILLS_PENDING_TRUST: Final[str] = "skills.pending_trust"
"""Warning code: project skills were held back because the project is not trusted."""
SKILLS_PROBLEM: Final[str] = "skills.problem"
"""Warning code: a skill directory was skipped, or loaded with a caveat."""
SKILLS_TIMEOUT: Final[str] = "skills.discovery_timeout"
"""Warning code: the search for skills took too long; the session has none."""
INSTRUCTIONS_PROBLEM: Final[str] = "instructions.problem"
"""Warning code: a project instruction file was passed over or cut."""

_MAX_LISTED: Final[int] = 10


def user_home(env: Mapping[str, str] | None = None) -> Path:
    """Return the user's home directory as ``env`` names it.

    ``USERPROFILE`` on Windows and ``HOME`` elsewhere, like ``Path.home()``, but read
    from the mapping the process was given, so a caller (a test) can point it
    somewhere else. Falls back to ``Path.home()``.
    """
    if env is not None:
        names = ("USERPROFILE", "HOME") if os.name == "nt" else ("HOME",)
        for name in names:
            value = env.get(name)
            if value:
                return Path(value)
    return Path.home()


def find_skills(
    workspace: Path,
    *,
    atrox_home: Path,
    project_trusted: bool,
    env: Mapping[str, str] | None = None,
    plugins: ActivePlugins | None = None,
) -> SkillCatalog:
    """Search the skill directories of ``workspace``, of the user and of the plugins.

    Plugin skills come from the installed, enabled plugins whose files are as
    approved (``atrox.extensions.plugins.load_installed``). Reads the disk.
    """
    if plugins is None:
        plugins = active_plugins(atrox_home, env if env is not None else {}, workspace)
    return discover_skills(
        project_dir=workspace,
        user_home=user_home(env),
        atrox_home=atrox_home,
        project_trusted=project_trusted,
        plugin_roots=plugins.skill_roots,
    )


def find_instructions(workspace: Path) -> ProjectInstructions:
    """Read the project instructions of ``workspace``. Reads the disk."""
    return load_project_instructions(workspace)


async def skills_extension(parts: SessionParts) -> Contribution:
    """The extension that gives a session its project instructions and its skills."""
    instructions = await asyncio.to_thread(find_instructions, parts.workspace)
    for problem in instructions.problems:
        parts.warn(
            INSTRUCTIONS_PROBLEM,
            f"project instructions: {problem.path}: {problem.reason}",
            {"path": problem.path},
        )
    if instructions.truncated:
        parts.warn(
            INSTRUCTIONS_PROBLEM,
            f"project instructions: {instructions.path} is {instructions.total_chars} "
            f"characters long; only the first {len(instructions.text)} are in the prompt",
            {"path": instructions.path or ""},
        )
    if not parts.config.skills.enabled:
        return Contribution(agents_md=instructions)
    timeout_s = parts.config.skills.discovery_timeout_s
    try:
        # On a timeout the worker thread is not stopped (threads cannot be); it
        # ends by itself within the directory limits of the discovery, and its
        # result is dropped.
        async with asyncio.timeout(timeout_s):
            catalog = await asyncio.to_thread(
                find_skills,
                parts.workspace,
                atrox_home=parts.paths.home,
                project_trusted=parts.project_trusted,
                env=parts.env,
                plugins=plugins_of(parts),
            )
    except TimeoutError:
        parts.warn(
            SKILLS_TIMEOUT,
            f"the search for skills took longer than {timeout_s:g} s; this session has none "
            "(skills.discovery_timeout_s raises the limit)",
            {"timeout_s": timeout_s},
        )
        return Contribution(agents_md=instructions)
    _report(parts, catalog)
    tools = (SkillTool(catalog),) if catalog.skills else ()
    return Contribution(
        tools=tools,
        agents_md=instructions,
        skills=SkillsListSlot(catalog),
        skills_summary=summarize_skills(catalog),
    )


def summarize_skills(catalog: SkillCatalog) -> SkillsSummary:
    """Return the names and problems of ``catalog`` (``Session.skills_overview``)."""
    return SkillsSummary(
        active=tuple(skill.name for skill in catalog.skills),
        pending_trust=tuple(pending.skill.name for pending in catalog.pending_trust),
        problems=tuple(
            f"{problem.name or '?'} ({problem.source}): {problem.reason}"
            for problem in catalog.problems
        ),
    )


def _report(parts: SessionParts, catalog: SkillCatalog) -> None:
    if catalog.pending_trust:
        names = [pending.skill.name for pending in catalog.pending_trust]
        shown = ", ".join(names[:_MAX_LISTED]) + (
            f" and {len(names) - _MAX_LISTED} more" if len(names) > _MAX_LISTED else ""
        )
        parts.warn(
            SKILLS_PENDING_TRUST,
            f"{len(names)} project skill{'s are' if len(names) != 1 else ' is'} not loaded "
            f"because this project is not trusted: {shown}. Run `atrox trust` to use "
            "the project's skills",
            {"skills": names},
        )
    for problem in catalog.problems:
        state = "skipped" if problem.skipped else "loaded"
        parts.warn(
            SKILLS_PROBLEM,
            f"skill {problem.name or '?'} ({problem.source}) {state}: {problem.reason}",
            {"skill": problem.name, "source": problem.source, "skipped": problem.skipped},
        )

"""Agent Skills (``docs/DESIGN.md`` section 8): discovery, the skills list, the ``skill`` tool.

Implements the Agent Skills standard (https://agentskills.io): a skill is a
directory with a ``SKILL.md`` (YAML frontmatter and Markdown instructions) and
optional bundled ``scripts/``, ``references/`` and ``assets/``. Skills written for
Claude Code, Codex or opencode work unchanged: the same directories are searched
and the same frontmatter is accepted.

Progressive disclosure, in three tiers:

1. ``listing``: name and one line per skill, always in the prompt prefix, under a
   token budget (``SkillsListSlot``);
2. ``tool``: the ``skill`` tool returns a skill's instructions when the model asks
   for them (``SkillTool``);
3. bundled files are opened with the ordinary ``read`` and ``bash`` tools at the
   sandbox path the ``skill`` tool reports.

``discovery`` documents the search roots, precedence and the trust rule for
project skills; ``frontmatter`` the parsing limits and validation.

Wiring, for the composition root (``atrox.app``), at session start::

    catalog = discover_skills(
        project_dir=project, user_home=Path.home(), atrox_home=config.paths.home,
        project_trusted=trusted, plugin_roots=plugin_skill_roots,
    )
    instructions = load_project_instructions(project)   # atrox.extensions.instructions
    registry = default_registry()
    if catalog.skills:                                    # no skills: no tool, no list
        registry = registry.extended([SkillTool(catalog)])
    prefix = build_prefix(
        registry.specs(), agents_md=instructions, skills=SkillsListSlot(catalog),
        memory_index=...,
    )
    # show catalog.problems, catalog.pending_trust and instructions.problems to the user

Both calls read the disk (run them in a worker thread from async code). A resumed
session keeps its stored prefix; build the ``SkillTool`` from a fresh
``discover_skills`` call so that the skills named in the stored list can be loaded.
"""

from atrox.extensions.skills.discovery import (
    PROJECT_SKILL_DIRS,
    USER_SKILL_DIRS,
    default_skill_roots,
    discover_plugin_skills,
    discover_skills,
)
from atrox.extensions.skills.frontmatter import (
    ParsedSkillFile,
    SkillFields,
    SkillFileError,
    parse_allowed_tools,
    parse_skill_file,
    read_skill_file,
    skill_fields,
)
from atrox.extensions.skills.listing import (
    DEFAULT_LIST_TOKENS,
    SkillsListSlot,
    render_skills_list,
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
from atrox.extensions.skills.tool import (
    DEFAULT_CACHE_DIR,
    SKILL_TOOL_NAME,
    SkillTool,
    SkillToolContext,
)

__all__ = [
    "DEFAULT_CACHE_DIR",
    "DEFAULT_LIST_TOKENS",
    "PROJECT_SKILL_DIRS",
    "SKILL_FILE_NAME",
    "SKILL_TOOL_NAME",
    "USER_SKILL_DIRS",
    "ParsedSkillFile",
    "PendingSkill",
    "Skill",
    "SkillCatalog",
    "SkillFields",
    "SkillFileError",
    "SkillProblem",
    "SkillRoot",
    "SkillScope",
    "SkillTool",
    "SkillToolContext",
    "SkillsListSlot",
    "default_skill_roots",
    "discover_plugin_skills",
    "discover_skills",
    "parse_allowed_tools",
    "parse_skill_file",
    "read_skill_file",
    "render_skills_list",
    "skill_fields",
]

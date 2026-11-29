"""Value types of the skills loader: a skill, where it came from, what went wrong."""

from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Final

__all__ = [
    "SKILL_FILE_NAME",
    "PendingSkill",
    "Skill",
    "SkillCatalog",
    "SkillProblem",
    "SkillRoot",
    "SkillScope",
]

SKILL_FILE_NAME: Final[str] = "SKILL.md"
"""The file that makes a directory a skill (exact name, as the standard requires)."""


class SkillScope(Enum):
    """Who put a skill where it was found."""

    PROJECT = "project"
    """In the project: written by the repository's authors, loaded only once the
    user trusts the project."""
    USER = "user"
    """In the user's home directory: installed by the user."""
    PLUGIN = "plugin"
    """Shipped by an installed plugin."""


@dataclass(frozen=True, slots=True)
class SkillRoot:
    """A directory whose sub-directories are skills.

    Attributes:
        path: The directory on the host.
        scope: Who owns it.
        label: How the root is named in messages, e.g. ``.agents/skills`` or
            ``~/.claude/skills``. No absolute host path.
        namespace: Prefix of the skill names of this root (``<namespace>:<name>``),
            as plugins use; ``None`` for none.
    """

    path: Path
    scope: SkillScope
    label: str
    namespace: str | None = None


@dataclass(frozen=True, slots=True)
class Skill:
    """One usable skill: its metadata (tier 1 of progressive disclosure) and location.

    The body of ``SKILL.md`` is not kept; the ``skill`` tool reads it when the
    skill is activated.

    Attributes:
        name: The name the model uses; unique in a catalogue. ``<plugin>:<name>``
            for a plugin skill.
        description: What the skill does and when to use it, as written.
        directory: The skill's directory on the host.
        scope: Who owns the skill.
        source: Label of the root it was found in (``SkillRoot.label``).
        license: The ``license`` field, if given.
        compatibility: The ``compatibility`` field, if given.
        metadata: The ``metadata`` map as sorted ``(key, value)`` pairs.
        allowed_tools: The ``allowed-tools`` entries, e.g. ``("Bash(git:*)",
            "Read")``. A *hint* for the policy layer: nothing in this package
            grants or enforces anything because of it.
        model_invocable: False if the skill sets ``disable-model-invocation``: it
            is left out of the list shown to the model and the ``skill`` tool
            refuses it; only the user can start it.
    """

    name: str
    description: str
    directory: Path
    scope: SkillScope
    source: str
    license: str | None = None
    compatibility: str | None = None
    metadata: tuple[tuple[str, str], ...] = ()
    allowed_tools: tuple[str, ...] = ()
    model_invocable: bool = True

    @property
    def skill_file(self) -> Path:
        """The skill's ``SKILL.md`` on the host."""
        return self.directory / SKILL_FILE_NAME


@dataclass(frozen=True, slots=True)
class SkillProblem:
    """Something the user should know about a skill directory.

    Attributes:
        name: The skill's name, or its directory name when no name could be read.
        source: Label of the root and the directory below it, e.g.
            ``.claude/skills/pdf``.
        reason: What is wrong, in words fit to show the user.
        skipped: True if the skill was not loaded; false for a warning about a
            skill that was loaded anyway.
    """

    name: str
    source: str
    reason: str
    skipped: bool = True


@dataclass(frozen=True, slots=True)
class PendingSkill:
    """A valid project skill held back until the user trusts the project.

    Attributes:
        skill: The skill as it would be loaded.
        reason: Why it was not loaded, in words fit to show the user.
    """

    skill: Skill
    reason: str


@dataclass(frozen=True, slots=True)
class SkillCatalog:
    """The skills of one session: an immutable snapshot taken at session start.

    Attributes:
        skills: The usable skills, sorted by name, names unique.
        pending_trust: Project skills waiting for the project to be trusted,
            sorted by name.
        problems: Skipped directories and warnings, in discovery order.
        project_dir: The project directory (mounted as the sandbox workspace), or
            ``None`` when there is no project.
    """

    skills: tuple[Skill, ...] = ()
    pending_trust: tuple[PendingSkill, ...] = ()
    problems: tuple[SkillProblem, ...] = ()
    project_dir: Path | None = None

    def get(self, name: str) -> Skill | None:
        """Return the skill called ``name``, or ``None``."""
        for skill in self.skills:
            if skill.name == name:
                return skill
        return None

    @property
    def names(self) -> tuple[str, ...]:
        """The names of the usable skills, sorted."""
        return tuple(skill.name for skill in self.skills)

"""The compact skills list of the prompt prefix (tier 1 of progressive disclosure).

Only a name and one line per skill are always in context; the instructions are
loaded by the ``skill`` tool when a task calls for them. The list is small on
purpose: a local model has a short context, so the whole section is held under a
token budget (``DEFAULT_LIST_TOKENS``, estimated with the providers' estimator).

To fit the budget, descriptions are cut to one line of at most 240 characters,
then shorter in fixed steps; if even the shortest form does not fit, the list ends
early (skills are in name order) with a line that says how many are missing and
how to see them. The text depends only on the skills given, so it is the same on
every run and can be frozen into the prefix.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final

from atrox.extensions.skills.model import Skill, SkillCatalog
from atrox.providers.tokens import estimate_text_tokens

__all__ = [
    "DEFAULT_LIST_TOKENS",
    "SKILLS_LIST_INTRO",
    "SkillsListSlot",
    "one_line",
    "render_skills_list",
]

DEFAULT_LIST_TOKENS: Final[int] = 600
"""Token budget of the skills list in the prefix."""

SKILLS_LIST_INTRO: Final[str] = (
    "Skills are ready-made instructions for particular kinds of task. When a task "
    "matches a skill below, call `skill` with its name before you start and follow "
    "what it returns."
)
"""The lines above the list: what skills are and how to load one."""

_DESCRIPTION_STEPS: Final[tuple[int, ...]] = (240, 160, 100, 60, 30)
_CUT_MARK: Final[str] = "..."


def one_line(text: str, max_chars: int) -> str:
    """Return ``text`` as one line (whitespace runs collapsed), cut to ``max_chars``."""
    line = " ".join(text.split())
    if len(line) <= max_chars:
        return line
    return line[: max(0, max_chars - len(_CUT_MARK))].rstrip() + _CUT_MARK


def render_skills_list(skills: Sequence[Skill], *, max_tokens: int = DEFAULT_LIST_TOKENS) -> str:
    """Render the skills list for the prompt prefix.

    Args:
        skills: The session's skills (``SkillCatalog.skills``). Skills that are
            not model-invocable are left out.
        max_tokens: Budget for the whole text, introduction included.

    Returns:
        The text, or the empty string when there is nothing to list (the slot is
        then left out of the prompt).
    """
    shown = sorted((skill for skill in skills if skill.model_invocable), key=lambda s: s.name)
    if not shown:
        return ""
    for width in _DESCRIPTION_STEPS:
        text = _render(shown, width, len(shown))
        if estimate_text_tokens(text) <= max_tokens:
            return text
    # Even the shortest form is too long: keep the largest number of skills that
    # fits. More skills never make the text shorter, so a binary search finds it.
    width = _DESCRIPTION_STEPS[-1]
    low, high = 0, len(shown) - 1
    while low < high:
        middle = (low + high + 1) // 2
        if estimate_text_tokens(_render(shown, width, middle)) <= max_tokens:
            low = middle
        else:
            high = middle - 1
    return _render(shown, width, low)


@dataclass(frozen=True, slots=True)
class SkillsListSlot:
    """The skills list as a prompt slot (the engine's ``PromptSlot`` shape).

    Give it to ``atrox.engine.build_prefix(..., skills=...)``. It holds an
    immutable catalogue, so rendering it twice gives the same text.

    Attributes:
        catalog: The session's skills.
        max_tokens: Token budget of the list.
    """

    catalog: SkillCatalog
    max_tokens: int = DEFAULT_LIST_TOKENS

    def render(self) -> str:
        """Return the list; empty when the session has no skill to show."""
        return render_skills_list(self.catalog.skills, max_tokens=self.max_tokens)


def _render(skills: Sequence[Skill], width: int, count: int) -> str:
    lines = [SKILLS_LIST_INTRO, ""]
    lines.extend(
        f"- {skill.name}: {one_line(skill.description, width)}" for skill in skills[:count]
    )
    missing = len(skills) - count
    if missing:
        lines.append(
            f"({missing} more {'skill is' if missing == 1 else 'skills are'} not shown: call "
            "`skill` without a name to list all of them.)"
        )
    return "\n".join(lines)

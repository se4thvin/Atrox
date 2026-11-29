"""Helpers that write skill directories for the skills tests."""

import os
from pathlib import Path
from typing import Final

import pytest

FIXTURE_SKILLS: Final[Path] = Path(__file__).parent / "fixtures" / "skills"
"""A skills root holding the hand-written, standard-format ``changelog-writer`` skill."""


def write_skill(  # noqa: PLR0913 - keyword-only knobs of one file
    root: Path,
    directory: str,
    *,
    name: str | None = None,
    description: str | None = "Does a thing. Use when the thing is needed.",
    extra: str = "",
    body: str = "# Steps\n\nDo the thing.",
) -> Path:
    """Write ``<root>/<directory>/SKILL.md`` and return the skill directory."""
    lines = ["---", f"name: {directory.rsplit('/', 1)[-1] if name is None else name}"]
    if description is not None:
        lines.append(f"description: {description}")
    if extra:
        lines.append(extra)
    lines += ["---", "", body, ""]
    return write_raw_skill(root, directory, "\n".join(lines).encode("utf-8"))


def write_raw_skill(root: Path, directory: str, content: bytes) -> Path:
    """Write ``content`` as the ``SKILL.md`` of ``<root>/<directory>``."""
    skill_dir = root.joinpath(*directory.split("/"))
    skill_dir.mkdir(parents=True, exist_ok=True)
    (skill_dir / "SKILL.md").write_bytes(content)
    return skill_dir


def symlink_or_skip(link: Path, target: Path, *, directory: bool = False) -> None:
    """Create a symbolic link, or skip the test where the platform refuses."""
    try:
        os.symlink(target, link, target_is_directory=directory)
    except (OSError, NotImplementedError) as exc:  # Windows without the privilege
        pytest.skip(f"symbolic links are not available: {exc}")

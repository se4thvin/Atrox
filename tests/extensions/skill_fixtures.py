"""Helpers that write skill directories for the skills tests."""

import os
from collections.abc import Mapping
from pathlib import Path
from typing import Final

import pytest

from atrox.sandbox.backend import Command, ExecResult
from atrox.sandbox.fake import FakeBackend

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


class ShellBackend(FakeBackend):
    """A fake sandbox that carries out the commands the skill tool runs.

    ``rm -rf -- <dir>`` and the swap script change ``files``; the check script
    passes (script a result with ``queue`` or ``on`` to make a command fail).
    """

    def _remove(self, path: str) -> None:
        prefix = f"/workspace/{path}/"
        for key in [key for key in self.files if key.startswith(prefix)]:
            del self.files[key]

    async def run(
        self,
        cmd: Command,
        *,
        cwd: str | None = None,
        env: Mapping[str, str] | None = None,
        timeout_s: float | None = None,
        stdin: bytes | None = None,
    ) -> ExecResult:
        """Record the call and, if it succeeds, apply its effect to ``files``."""
        result = await super().run(cmd, cwd=cwd, env=env, timeout_s=timeout_s, stdin=stdin)
        assert not isinstance(cmd, str)
        assert timeout_s is not None
        if not result.ok:
            return result
        if cmd[0] == "rm":
            assert list(cmd[:3]) == ["rm", "-rf", "--"]
            self._remove(cmd[3])
        elif cmd[3] == "skill-cache-swap":
            staging, target, old = cmd[4:7]
            self._remove(old)
            self._remove(target)
            prefix = f"/workspace/{staging}/"
            for key in [key for key in self.files if key.startswith(prefix)]:
                self.files[f"/workspace/{target}/{key[len(prefix) :]}"] = self.files.pop(key)
        else:
            assert list(cmd[:2]) == ["sh", "-c"]
            assert cmd[3] == "skill-cache-check"
        return result

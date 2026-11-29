"""The result type of ``atrox doctor`` and its checks of the session's subsystems.

:func:`check_subsystems` reports memory, project instructions, skills, MCP
servers, snapshots and the audit log, as a session in the workspace would find
them. Like the rest of the doctor it changes nothing and starts nothing: MCP
servers are read from their files, not connected (``atrox mcp list --probe``
does that).
"""

import asyncio
import os
import shutil
from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Final

from atrox.app.mcpctl import mcp_overview
from atrox.app.memoryctl import memory_overview
from atrox.app.paths import AppPaths
from atrox.app.safetyctl import git_available, snapshots_overview, verify_audit
from atrox.app.skillsctl import find_instructions, find_skills
from atrox.core import AtroxConfig, AtroxError

__all__ = ["CheckResult", "CheckStatus", "check_subsystems"]

_MIB: Final[int] = 1024 * 1024


class CheckStatus(Enum):
    """Outcome of one check."""

    OK = "ok"
    WARN = "warn"
    FAIL = "fail"


@dataclass(frozen=True, slots=True)
class CheckResult:
    """The outcome of one check.

    Attributes:
        name: Short name of what was checked.
        status: The outcome.
        detail: What was found.
        fix: What to do about it; ``None`` when nothing needs doing.
    """

    name: str
    status: CheckStatus
    detail: str
    fix: str | None = None


async def check_subsystems(
    config: AtroxConfig,
    workspace: Path,
    *,
    env: Mapping[str, str],
    project_trusted: bool,
) -> list[CheckResult]:
    """Check memory, instructions, skills, MCP, snapshots and the audit log, in order."""
    results = [
        await asyncio.to_thread(_check_memory, config, workspace),
        *await asyncio.to_thread(_check_skills, config, workspace, env, project_trusted),
        await asyncio.to_thread(_check_mcp, config, workspace, env),
        await _check_snapshots(config, workspace, env),
        await asyncio.to_thread(_check_audit, config),
    ]
    return results


def _check_memory(config: AtroxConfig, workspace: Path) -> CheckResult:
    if not config.memory.enabled:
        return CheckResult("memory", CheckStatus.OK, "off (memory.enabled = false)")
    try:
        overview = memory_overview(workspace)
    except (AtroxError, OSError) as exc:
        return CheckResult(
            "memory", CheckStatus.WARN, f"cannot be read: {exc}", "sessions run without memory"
        )
    if not overview.exists:
        return CheckResult(
            "memory",
            CheckStatus.OK,
            f"none yet ({overview.directory} is made by the first session)",
        )
    detail = (
        f"{overview.notes} notes ({overview.active} active), {overview.sessions} handoff "
        f"entries in {overview.directory}"
    )
    if overview.invalid:
        return CheckResult(
            "memory",
            CheckStatus.WARN,
            f"{detail}; {len(overview.invalid)} files are not valid notes",
            "`atrox memory show` names them; `atrox memory garden` proposes fixes",
        )
    if overview.inbox:
        return CheckResult(
            "memory",
            CheckStatus.WARN,
            f"{detail}; {overview.inbox} notes wait in the inbox",
            "review them with `atrox memory show` (they came from a session that read "
            "untrusted content)",
        )
    return CheckResult("memory", CheckStatus.OK, detail)


def _check_skills(
    config: AtroxConfig, workspace: Path, env: Mapping[str, str], project_trusted: bool
) -> list[CheckResult]:
    results: list[CheckResult] = []
    instructions = find_instructions(workspace)
    if instructions.path:
        status = (
            CheckStatus.WARN if instructions.problems or instructions.truncated else CheckStatus.OK
        )
        note = (
            f"; only {len(instructions.text)} of {instructions.total_chars} characters fit"
            if instructions.truncated
            else ""
        )
        results.append(CheckResult("instructions", status, f"{instructions.path}{note}"))
    else:
        results.append(
            CheckResult("instructions", CheckStatus.OK, "no AGENTS.md (or CLAUDE.md) found")
        )
    if not config.skills.enabled:
        results.append(CheckResult("skills", CheckStatus.OK, "off (skills.enabled = false)"))
        return results
    catalog = find_skills(
        workspace,
        atrox_home=AppPaths.from_config(config).home,
        project_trusted=project_trusted,
        env=env,
    )
    detail = f"{len(catalog.skills)} skills"
    if catalog.pending_trust:
        names = ", ".join(pending.skill.name for pending in catalog.pending_trust)
        results.append(
            CheckResult(
                "skills",
                CheckStatus.WARN,
                f"{detail}; held back because the project is not trusted: {names}",
                "`atrox trust` if you trust this project",
            )
        )
    elif catalog.problems:
        results.append(
            CheckResult(
                "skills",
                CheckStatus.WARN,
                f"{detail}; {len(catalog.problems)} problems",
                "`atrox skills list` names them",
            )
        )
    else:
        results.append(CheckResult("skills", CheckStatus.OK, detail))
    return results


def _command_missing(definition: Mapping[str, object] | None) -> str | None:
    command = definition.get("command") if definition is not None else None
    if not isinstance(command, str) or not command:
        return None
    if os.path.dirname(command):
        return None if Path(command).exists() else command
    return None if shutil.which(command) is not None else command


def _check_mcp(config: AtroxConfig, workspace: Path, env: Mapping[str, str]) -> CheckResult:
    try:
        overview = mcp_overview(config, workspace, env=env)
    except (AtroxError, OSError) as exc:
        return CheckResult("mcp", CheckStatus.WARN, f"cannot be read: {exc}")
    if not overview.servers and not overview.problems:
        return CheckResult("mcp", CheckStatus.OK, f"no servers ({overview.user_file})")
    enabled = [row for row in overview.servers if row.status == "enabled"]
    pending = [row.name for row in overview.servers if row.status in ("pending", "changed")]
    missing = [
        f"{row.name} ({command})"
        for row in enabled
        if (command := _command_missing(row.definition)) is not None
    ]
    detail = f"{len(enabled)} servers: {', '.join(row.name for row in enabled) or '-'}"
    if missing:
        return CheckResult(
            "mcp",
            CheckStatus.WARN,
            f"{detail}; command not found: {', '.join(missing)}",
            "install it, or fix the server's `command`",
        )
    if pending:
        return CheckResult(
            "mcp",
            CheckStatus.WARN,
            f"{detail}; waiting for approval: {', '.join(pending)}",
            "review with `atrox mcp trust`",
        )
    if overview.problems:
        return CheckResult(
            "mcp", CheckStatus.WARN, f"{detail}; {overview.problems[0]}", "`atrox mcp list`"
        )
    return CheckResult("mcp", CheckStatus.OK, detail + " (`atrox mcp list --probe` connects)")


async def _check_snapshots(
    config: AtroxConfig, workspace: Path, env: Mapping[str, str]
) -> CheckResult:
    if not config.snapshots.enabled:
        return CheckResult(
            "snapshots",
            CheckStatus.WARN,
            "off (snapshots.enabled = false): `atrox undo` has nothing to restore",
        )
    if git_available(env) is None:
        return CheckResult(
            "snapshots",
            CheckStatus.WARN,
            "git was not found: no snapshots are taken",
            "install git 2.32 or newer",
        )
    try:
        overview = await snapshots_overview(config, workspace, env=env)
    except AtroxError as exc:
        return CheckResult("snapshots", CheckStatus.WARN, f"cannot be read: {exc}")
    if overview.size is None:
        return CheckResult("snapshots", CheckStatus.OK, "none yet (taken before each write step)")
    return CheckResult(
        "snapshots",
        CheckStatus.OK,
        f"{len(overview.snapshots)} snapshots ({len(overview.undoable)} undoable), "
        f"{overview.size.bytes / _MIB:.1f} MiB in {overview.store_dir}",
    )


def _check_audit(config: AtroxConfig) -> CheckResult:
    location = AppPaths.from_config(config).audit
    try:
        report = verify_audit(config)
    except (AtroxError, OSError) as exc:
        return CheckResult("audit log", CheckStatus.FAIL, f"{location}: {exc}")
    if not report.ok:
        first = report.issues[0].message if report.issues else "damaged"
        return CheckResult(
            "audit log",
            CheckStatus.FAIL,
            f"{location}: {first}",
            "`atrox audit verify` lists every problem",
        )
    return CheckResult("audit log", CheckStatus.OK, f"{report.records} records, chain intact")

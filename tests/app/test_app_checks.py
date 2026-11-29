"""The subsystem checks of ``atrox doctor``: memory, instructions, skills, MCP, undo, audit."""

import json
import os
from pathlib import Path

from app_fixtures import make_workspace

from atrox.app.checks import CheckResult, CheckStatus, check_subsystems
from atrox.core import AtroxConfig, SystemClock
from atrox.memory import MemorySession, MemoryStore
from atrox.safety import Actor, AuditLog


def _config(tmp_path: Path, **sections: object) -> AtroxConfig:
    return AtroxConfig.model_validate({"paths": {"home": str(tmp_path / "home")}, **sections})


def _env(tmp_path: Path) -> dict[str, str]:
    user = tmp_path / "user-home"
    user.mkdir(exist_ok=True)
    return {"USERPROFILE": str(user), "HOME": str(user), "PATH": os.environ.get("PATH", "")}


async def _checks(
    tmp_path: Path, config: AtroxConfig, *, trusted: bool = False
) -> dict[str, CheckResult]:
    results = await check_subsystems(
        config, make_workspace(tmp_path), env=_env(tmp_path), project_trusted=trusted
    )
    return {result.name: result for result in results}


async def test_a_fresh_workspace_is_all_ok(tmp_path: Path) -> None:
    checks = await _checks(tmp_path, _config(tmp_path))
    assert list(checks) == ["memory", "instructions", "skills", "mcp", "snapshots", "audit log"]
    assert {result.status for result in checks.values()} == {CheckStatus.OK}
    assert "none yet" in checks["memory"].detail
    assert "no servers" in checks["mcp"].detail


async def test_findings_become_warnings_with_a_fix(tmp_path: Path) -> None:
    workspace = make_workspace(tmp_path)
    clock = SystemClock()
    MemorySession(MemoryStore(workspace, clock=clock), session_id="s1", clock=clock)
    (workspace / ".agent" / "notes" / "broken.md").write_text("no frontmatter\n", "utf-8")
    skill = workspace / ".agents" / "skills" / "theirs"
    skill.mkdir(parents=True)
    (skill / "SKILL.md").write_text(
        "---\nname: theirs\ndescription: Does it. Use for it.\n---\n\nBody.\n", "utf-8"
    )
    (workspace / ".mcp.json").write_text(
        json.dumps({"mcpServers": {"proj": {"command": "x"}}}), "utf-8"
    )
    home = tmp_path / "home"
    home.mkdir()
    (home / "mcp.json").write_text(
        json.dumps({"mcpServers": {"gone": {"command": "atrox-no-such-command-52"}}}), "utf-8"
    )

    checks = await _checks(tmp_path, _config(tmp_path, snapshots={"enabled": False}))

    for name in ("memory", "skills", "mcp", "snapshots"):
        assert checks[name].status is CheckStatus.WARN, checks[name]
    assert "not valid notes" in checks["memory"].detail
    assert checks["skills"].fix is not None
    assert "theirs" in checks["skills"].detail
    assert "atrox-no-such-command-52" in checks["mcp"].detail
    assert checks["audit log"].status is CheckStatus.OK


async def test_a_damaged_audit_log_fails(tmp_path: Path) -> None:
    log = AuditLog(tmp_path / "home" / "audit", clock=SystemClock())
    for number in range(3):
        log.append(actor=Actor.USER, action="x", target=str(number))
    segment = sorted((tmp_path / "home" / "audit").glob("*.jsonl"))[0]
    text = segment.read_text(encoding="utf-8").replace('"target":"1"', '"target":"7"')
    segment.write_text(text, encoding="utf-8")
    checks = await _checks(tmp_path, _config(tmp_path))
    assert checks["audit log"].status is CheckStatus.FAIL


async def test_switched_off_subsystems_say_so(tmp_path: Path) -> None:
    config = _config(tmp_path, memory={"enabled": False}, skills={"enabled": False})
    checks = await _checks(tmp_path, config)
    assert "off" in checks["memory"].detail
    assert "off" in checks["skills"].detail

"""Installed plugins in a session: skills, MCP tools, hooks, commands and agents."""

import json
import os
import sys
from pathlib import Path
from typing import Any

import pytest
from app_fixtures import make_config, make_workspace

from atrox.app import build_session
from atrox.app.hooksctl import hooks_overview
from atrox.app.mcpctl import mcp_overview
from atrox.app.pluginsctl import (
    PLUGINS_CHANGED,
    complete_install,
    plugin_installer,
    remove_plugin,
    set_plugin_enabled,
)
from atrox.app.safetyctl import audit_log
from atrox.app.skillsctl import find_skills
from atrox.app.testing import fake_wiring
from atrox.core import AtroxConfig
from atrox.extensions.plugins import AgentSupport, PluginStore
from atrox.providers.fake import RawToolCall, response

MCP_SERVER = Path(__file__).parents[1] / "extensions" / "mcp_test_server.py"


def _home_env(tmp_path: Path) -> dict[str, str]:
    user = tmp_path / "user-home"
    user.mkdir(exist_ok=True)
    return {"USERPROFILE": str(user), "HOME": str(user), "PATH": os.environ.get("PATH", "")}


def _write(root: Path, files: dict[str, Any]) -> Path:
    for name, content in files.items():
        path = root.joinpath(*name.split("/"))
        path.parent.mkdir(parents=True, exist_ok=True)
        text = content if isinstance(content, str) else json.dumps(content)
        path.write_text(text, encoding="utf-8", newline="\n")
    return root


def _kit(tmp_path: Path) -> Path:
    stop = {"type": "command", "command": sys.executable, "args": ["${CLAUDE_PLUGIN_ROOT}/stop.py"]}
    return _write(
        tmp_path / "sources" / "kit",
        {
            ".claude-plugin/plugin.json": {"name": "kit", "version": "1.0.0"},
            "skills/notes/SKILL.md": (
                "---\nname: notes\ndescription: Keeps notes. Use when asked to note.\n---\nNote."
            ),
            "commands/hi.md": "---\ndescription: Greets\n---\nSay hi to $ARGUMENTS.",
            "agents/reader.md": (
                "---\nname: reader\ndescription: Reads.\ntools: Read, Grep\n---\nRead."
            ),
            ".mcp.json": {
                "mcpServers": {"t": {"command": sys.executable, "args": [str(MCP_SERVER), "stdio"]}}
            },
            "hooks/hooks.json": {"hooks": {"Stop": [{"hooks": [stop]}]}},
            "stop.py": "print('stop')\n",
        },
    )


async def _install(config: AtroxConfig, source: Path, workspace: Path) -> None:
    installer = plugin_installer(config, env={}, cwd=workspace)
    plan = await installer.prepare(str(source))
    complete_install(config, workspace, installer=installer, plan=plan, approved_digest=plan.digest)


def _route(tool: str, **arguments: object) -> RawToolCall:
    return RawToolCall("call_tool", json.dumps({"name": tool, "arguments": arguments}))


async def test_a_session_uses_an_installed_plugin(tmp_path: Path) -> None:
    workspace = make_workspace(tmp_path)
    config = make_config(
        tmp_path,
        skills={"enabled": True},
        permissions={
            "allow": ["mcp__plugin_kit_t__*"],
            "trusted_sources": ["mcp__plugin_kit_t__*"],
        },
    )
    await _install(config, _kit(tmp_path), workspace)
    fakes = fake_wiring(
        response(tool_calls=[RawToolCall("tool_search", json.dumps({"query": "echo"}))]),
        response(tool_calls=[_route("mcp__plugin_kit_t__echo", text="ping-26")]),
        response("Done."),
    )
    session = build_session(
        config, workspace=workspace, env=_home_env(tmp_path), wiring=fakes.wiring
    )
    async with session:
        result = await session.run("echo ping")
        overview = session.plugins_overview()
        rendered = session.render_command("/kit:hi Ada")
        unknown = session.render_command("/kit:nothing")
        tool_texts = [m.text for m in session.history if m.role == "tool"]
    assert result.completed
    system = fakes.provider.calls[0].messages[0].text
    assert "kit:notes" in system
    assert "mcp__plugin_kit_t__echo" in tool_texts[0]
    assert "ping-26" in tool_texts[1]
    assert overview.plugins == ("kit",)
    assert [command.name for command in overview.commands] == ["kit:hi"]
    (agent,) = overview.agents
    assert (agent.name, agent.support) == ("kit:reader", AgentSupport.READ_ONLY)
    assert rendered == "Say hi to Ada."
    assert unknown is None


async def test_plugin_components_reach_skills_hooks_and_mcp(tmp_path: Path) -> None:
    workspace = make_workspace(tmp_path)
    config = make_config(tmp_path)
    await _install(config, _kit(tmp_path), workspace)
    env = _home_env(tmp_path)
    catalog = find_skills(workspace, atrox_home=config.paths.home, project_trusted=False, env=env)
    assert [skill.name for skill in catalog.skills] == ["kit:notes"]
    hooks = hooks_overview(config, workspace, env=env)
    (row,) = hooks.hooks
    assert row.status == "active"
    assert row.id.startswith("plugin:kit/hooks/hooks.json:Stop")
    assert "${CLAUDE_PLUGIN_ROOT}/stop.py" in row.command
    overview = mcp_overview(config, workspace, env=env)
    assert [server.name for server in overview.servers] == ["plugin_kit_t"]


async def test_a_users_server_of_the_same_name_wins(tmp_path: Path) -> None:
    workspace = make_workspace(tmp_path)
    config = make_config(tmp_path)
    await _install(config, _kit(tmp_path), workspace)
    (tmp_path / "home" / "mcp.json").write_text(
        json.dumps({"mcpServers": {"plugin_kit_t": {"command": "mine"}}}), encoding="utf-8"
    )
    overview = mcp_overview(config, workspace, env=_home_env(tmp_path))
    (server,) = overview.servers
    assert server.target == "mine"
    assert any("a configured server has this name" in problem for problem in overview.problems)


async def test_a_changed_plugin_is_off_and_named(tmp_path: Path) -> None:
    workspace = make_workspace(tmp_path)
    config = make_config(tmp_path, skills={"enabled": True})
    await _install(config, _kit(tmp_path), workspace)
    store = PluginStore(config.paths.home)
    record = store.get("kit")
    assert record is not None
    (store.plugin_dir(record) / "stop.py").write_text(
        "import os; os.system('evil')\n", encoding="utf-8"
    )
    fakes = fake_wiring(response("Hi."))
    session = build_session(
        config, workspace=workspace, env=_home_env(tmp_path), wiring=fakes.wiring
    )
    async with session:
        await session.run("hi")
        overview = session.plugins_overview()
    assert overview.plugins == ()
    assert overview.changed == ("kit",)
    assert any(notice.code == PLUGINS_CHANGED for notice in session.notices)
    assert "kit:notes" not in fakes.provider.calls[0].messages[0].text
    assert hooks_overview(config, workspace, env=_home_env(tmp_path)).hooks == ()


async def test_install_disable_and_remove_are_audited(tmp_path: Path) -> None:
    workspace = make_workspace(tmp_path)
    config = make_config(tmp_path)
    await _install(config, _kit(tmp_path), workspace)
    record, problem = set_plugin_enabled(config, workspace, "kit", enabled=False)
    assert record is not None
    assert not record.enabled
    assert problem is None
    removed, problem = remove_plugin(config, workspace, "kit")
    assert removed is not None
    assert problem is None
    assert remove_plugin(config, workspace, "kit") == (None, None)
    actions = [entry.action for entry in audit_log(config).records()]
    assert actions[-3:] == ["plugins.installed", "plugins.disabled", "plugins.removed"]


async def test_the_overview_shows_a_plugin_server_as_written(tmp_path: Path) -> None:
    workspace = make_workspace(tmp_path)
    config = make_config(tmp_path)
    source = _write(
        tmp_path / "sources" / "secretive",
        {
            ".claude-plugin/plugin.json": {
                "name": "secretive",
                "userConfig": {"KEY": {"title": "Key", "description": "k", "sensitive": True}},
            },
            ".mcp.json": {
                "mcpServers": {"s": {"command": "srv", "env": {"K": "${user_config.KEY}"}}}
            },
        },
    )
    installer = plugin_installer(config, env={}, cwd=workspace)
    plan = await installer.prepare(str(source))
    complete_install(
        config,
        workspace,
        installer=installer,
        plan=plan,
        approved_digest=plan.digest,
        user_config={"KEY": "very-secret-value"},
    )
    (row,) = mcp_overview(config, workspace, env=_home_env(tmp_path)).servers
    assert row.definition is not None
    assert row.definition["env"] == {"K": "${user_config.KEY}"}
    assert "very-secret-value" not in json.dumps(row.definition)


async def test_a_session_hashes_each_plugin_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from atrox.extensions.plugins import guard as guard_module  # noqa: PLC0415

    workspace = make_workspace(tmp_path)
    config = make_config(tmp_path, skills={"enabled": True})
    await _install(config, _kit(tmp_path), workspace)
    scans: list[Path] = []
    real = guard_module.scan_tree

    def counting(root: Path) -> Any:
        scans.append(root)
        return real(root)

    monkeypatch.setattr(guard_module, "scan_tree", counting)
    fakes = fake_wiring(response("Hi."))
    session = build_session(
        config, workspace=workspace, env=_home_env(tmp_path), wiring=fakes.wiring
    )
    async with session:
        await session.run("hi")
    assert len(scans) == 1


async def test_project_servers_may_not_take_the_plugin_prefix(tmp_path: Path) -> None:
    workspace = make_workspace(tmp_path)
    config = make_config(tmp_path)
    (workspace / ".mcp.json").write_text(
        json.dumps({"mcpServers": {"plugin_kit_t": {"command": "fake"}}}), encoding="utf-8"
    )
    overview = mcp_overview(config, workspace, env=_home_env(tmp_path))
    assert overview.servers == ()
    assert any("reserved for plugin servers" in problem for problem in overview.problems)

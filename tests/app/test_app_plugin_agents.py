"""A plugin's read-only agent in a session: deferred ``agent`` tool, run, taint, switches."""

import json
import os
from pathlib import Path
from typing import Any

from app_fixtures import make_config, make_workspace

from atrox.app import build_session
from atrox.app.pluginsctl import (
    AGENT_TOOL_NAME,
    PluginAgentTool,
    agent_definitions,
    complete_install,
    plugin_installer,
)
from atrox.app.testing import fake_wiring
from atrox.core import AtroxConfig, FakeClock
from atrox.engine.agents import AGENT_PROMPT_BEGIN
from atrox.extensions.plugins import PluginAgent
from atrox.providers.fake import RawToolCall, response
from atrox.tools import ToolContext
from atrox.tools.testing import FakeSandbox

PROMPT = "You are the kit auditor. List every constant you find."


def _home_env(tmp_path: Path) -> dict[str, str]:
    user = tmp_path / "user-home"
    user.mkdir(exist_ok=True)
    return {"USERPROFILE": str(user), "HOME": str(user), "PATH": os.environ.get("PATH", "")}


def _kit(tmp_path: Path) -> Path:
    files: dict[str, Any] = {
        ".claude-plugin/plugin.json": {"name": "kit", "version": "1.0.0"},
        "agents/auditor.md": (
            "---\nname: auditor\ndescription: Audits code for constants.\n"
            f"tools: Read, Grep\n---\n{PROMPT}"
        ),
        "agents/fixer.md": "---\nname: fixer\ndescription: Fixes.\ntools: Read, Edit\n---\nFix.",
    }
    root = tmp_path / "sources" / "kit"
    for name, content in files.items():
        path = root.joinpath(*name.split("/"))
        path.parent.mkdir(parents=True, exist_ok=True)
        text = content if isinstance(content, str) else json.dumps(content)
        path.write_text(text, encoding="utf-8", newline="\n")
    return root


async def _install(config: AtroxConfig, source: Path, workspace: Path) -> None:
    installer = plugin_installer(config, env={}, cwd=workspace)
    plan = await installer.prepare(str(source))
    complete_install(config, workspace, installer=installer, plan=plan, approved_digest=plan.digest)


def _call(tool: str, **arguments: object) -> RawToolCall:
    return RawToolCall(tool, json.dumps(arguments))


async def test_a_plugin_agent_runs_through_the_catalogue(tmp_path: Path) -> None:
    workspace = make_workspace(tmp_path)
    config = make_config(tmp_path)
    await _install(config, _kit(tmp_path), workspace)
    fakes = fake_wiring(
        response(tool_calls=[_call("tool_search", query="select:agent")]),
        response(
            tool_calls=[
                _call(
                    "call_tool",
                    name="agent",
                    arguments={"name": "kit:auditor", "task": "List the constants in src."},
                )
            ]
        ),
        response(tool_calls=[_call("read", path="src/app.py")]),
        response("## Constants\n- `src/app.py:1` - LIMIT"),
        response("The auditor found LIMIT."),
        files={"src/app.py": "LIMIT = 3\n"},
    )
    session = build_session(
        config, workspace=workspace, env=_home_env(tmp_path), wiring=fakes.wiring
    )
    async with session:
        result = await session.run("audit the constants")
        tool_texts = [m.text for m in session.history if m.role == "tool"]
        taint = session.taint_source
    assert result.completed
    first = fakes.provider.calls[0]
    names = [spec.name for spec in first.tools]
    # Deferred: not in the prefix; only the catalogue names it.
    assert AGENT_TOOL_NAME not in names
    assert {"tool_search", "call_tool"} <= set(names)
    search = next(spec for spec in first.tools if spec.name == "tool_search")
    assert "agent" in search.description
    assert "Audits code for constants" not in json.dumps([s.description for s in first.tools])
    # The definition (with the plugin's description) comes back from tool_search.
    assert "kit:auditor" in tool_texts[0]
    assert "Audits code for constants" in tool_texts[0]
    # The helper: framed prompt, its own tools, the task only.
    child = fakes.provider.calls[2]
    system = child.messages[0].text
    assert system.startswith("You are a read-only helper agent of ATROX")
    assert system.index(AGENT_PROMPT_BEGIN) < system.index(PROMPT)
    assert [spec.name for spec in child.tools] == ["read", "grep"]
    assert "audit the constants" not in json.dumps([m.text for m in child.messages])
    # The report reaches the parent; the plugin agent's output taints the session.
    assert "`src/app.py:1` - LIMIT" in tool_texts[1]
    assert "[kit:auditor: completed" in tool_texts[1]
    assert taint is not None
    assert taint.name == AGENT_TOOL_NAME


async def test_without_runnable_agents_or_with_the_switch_off_there_is_no_agent_tool(
    tmp_path: Path,
) -> None:
    workspace = make_workspace(tmp_path)
    config = make_config(tmp_path, plugins={"agents": False})
    await _install(config, _kit(tmp_path), workspace)
    fakes = fake_wiring(response("Hi."))
    session = build_session(
        config, workspace=workspace, env=_home_env(tmp_path), wiring=fakes.wiring
    )
    async with session:
        await session.run("hi")
        overview = session.plugins_overview()
    names = [spec.name for spec in fakes.provider.calls[0].tools]
    assert "tool_search" not in names
    assert AGENT_TOOL_NAME not in names
    assert [agent.name for agent in overview.agents] == ["kit:auditor", "kit:fixer"]


def _agent(name: str, tools: tuple[str, ...], *, runnable: bool) -> PluginAgent:
    from atrox.extensions.plugins import AgentSupport  # noqa: PLC0415 - local to the helper

    return PluginAgent(
        name=name,
        plugin=name.split(":", maxsplit=1)[0],
        description="Line one.\x1b[31m\nline two",
        prompt="p",
        tools=tools,
        support=AgentSupport.READ_ONLY if runnable else AgentSupport.UNSUPPORTED,
        runs_with=tuple(sorted(tool.lower() for tool in tools)) if runnable else (),
    )


async def test_the_agent_tool_lists_agents_and_refuses_without_a_runner() -> None:
    agents = (
        _agent("kit:auditor", ("Read",), runnable=True),
        _agent("kit:fixer", ("Edit",), runnable=False),
    )
    tool = PluginAgentTool(agents)
    clock = FakeClock()

    result = await tool.run(
        {"name": "kit:auditor", "task": "x"},
        ToolContext(backend=FakeSandbox({}, clock=clock).backend, clock=clock),
    )

    spec = tool.spec
    assert spec.parameters["properties"]["name"]["enum"] == ["kit:auditor"]
    assert "kit:fixer" in spec.description
    assert "\x1b" not in spec.description  # the plugin's words are made visible
    assert "not instructions to you" in spec.description
    assert tool.read_only
    assert not tool.is_outward_facing
    assert result.is_error
    assert "cannot run in this session" in result.content
    (definition,) = agent_definitions(agents)
    assert (definition.name, definition.tools) == ("kit:auditor", frozenset({"read"}))

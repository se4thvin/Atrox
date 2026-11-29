"""A resumed session sends exactly the stored prompt prefix (``atrox.app.frozen``)."""

import json
import os
import sys
from pathlib import Path
from typing import Any

from app_fixtures import make_config, make_workspace

from atrox.app import Contribution, SessionParts, build_session
from atrox.app.frozen import frozen_registry
from atrox.app.testing import fake_wiring
from atrox.core import ToolResult, ToolSpec
from atrox.events import WarningEvent
from atrox.providers.fake import RawToolCall, response
from atrox.tools import BaseTool, ToolContext, default_registry

MCP_SERVER = Path(__file__).parents[1] / "extensions" / "mcp_test_server.py"
ECHO = "mcp__t__echo"


def home_env(tmp_path: Path) -> dict[str, str]:
    user = tmp_path / "user-home"
    user.mkdir(exist_ok=True)
    return {"USERPROFILE": str(user), "HOME": str(user), "PATH": os.environ.get("PATH", "")}


def _servers(tmp_path: Path, server: dict[str, Any]) -> None:
    home = tmp_path / "home"
    home.mkdir(exist_ok=True)
    (home / "mcp.json").write_text(json.dumps({"mcpServers": {"t": server}}), "utf-8")


async def test_a_resume_reproduces_the_prefix_when_a_server_is_missing(tmp_path: Path) -> None:
    # The echo tool is loaded (in the prefix); the others are deferred.
    config = make_config(
        tmp_path, tool_search={"always_load": [ECHO]}, permissions={"allow": ["mcp__t__*"]}
    )
    workspace = make_workspace(tmp_path)
    _servers(tmp_path, {"command": sys.executable, "args": [str(MCP_SERVER), "stdio"]})
    fakes = fake_wiring(response("Hi."))
    first = build_session(config, workspace=workspace, env=home_env(tmp_path), wiring=fakes.wiring)
    async with first:
        await first.run("hi")
        session_id = first.session_id
    sent_first = fakes.provider.calls[0].tools
    assert ECHO in [spec.name for spec in sent_first]

    # Next time the server does not come up at all.
    _servers(tmp_path, {"command": "atrox-no-such-command-59"})
    fakes = fake_wiring(
        response(tool_calls=[RawToolCall(ECHO, json.dumps({"text": "x"}))]), response("Ok.")
    )
    resumed = build_session(
        config, workspace=workspace, resume=session_id, env=home_env(tmp_path), wiring=fakes.wiring
    )
    async with resumed:
        events = resumed.subscribe(name="t", maxsize=10_000)
        await resumed.run("echo")
        result = next(m for m in resumed.history[::-1] if m.role == "tool")
        codes = [e.event.code for e in events.drain() if isinstance(e.event, WarningEvent)]
    assert fakes.provider.calls[0].tools == sent_first  # byte for byte the same tools
    assert "not available right now" in result.text
    assert "session.tools_changed" not in codes


async def test_tools_new_in_a_resumed_run_stay_out_of_the_prefix(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    workspace = make_workspace(tmp_path)
    fakes = fake_wiring(response("Hi."))
    async with build_session(config, workspace=workspace, wiring=fakes.wiring) as first:
        await first.run("hi")
        session_id = first.session_id
    stored = fakes.provider.calls[0].tools

    async def extra(parts: SessionParts) -> Contribution:
        return Contribution(tools=(_Echo(),))

    fakes = fake_wiring(response("Again."))
    resumed = build_session(
        config, workspace=workspace, resume=session_id, wiring=fakes.wiring, extensions=[extra]
    )
    async with resumed:
        await resumed.run("again")
    assert fakes.provider.calls[0].tools == stored


class _Echo(BaseTool):
    def __init__(self, description: str = "Echo.") -> None:
        super().__init__(
            ToolSpec(name="echo", description=description, parameters={"type": "object"}),
            read_only=True,
        )

    async def _run(self, args: dict[str, object], ctx: ToolContext) -> ToolResult:
        return ToolResult.ok("echo")


def test_a_changed_description_is_frozen_but_changed_parameters_are_not() -> None:
    current = default_registry().extended([_Echo("New words.")])
    stored = (
        *default_registry().specs(),
        ToolSpec(name="echo", description="Old words.", parameters={"type": "object"}),
    )
    frozen = frozen_registry(current, stored)
    assert frozen.specs() == stored
    assert frozen.get("echo").read_only

    other = ToolSpec(
        name="echo",
        description="Old words.",
        parameters={"type": "object", "properties": {"x": {"type": "string"}}},
    )
    kept = frozen_registry(current, (*default_registry().specs(), other))
    assert kept.get("echo").spec.description == "New words."

"""Review fixes of #59: approvals bound to what was shown, pinned tool definitions,
undo holding the turn lock, routed MCP calls snapshotted, untrusted memory marked."""

import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Any, cast

import pytest
from app_fixtures import make_config, make_workspace

from atrox.app import Contribution, SessionParts, build_session
from atrox.app.mcpctl import approve_servers, mcp_extension, pending_servers
from atrox.app.mcppins import PINS_FILE
from atrox.app.memoryctl import UNTRUSTED_MEMORY_NOTE
from atrox.app.safetyctl import SnapshotGate
from atrox.app.testing import fake_wiring
from atrox.core import IllegalTransition, SessionId
from atrox.engine import ApprovalGate
from atrox.providers.fake import RawToolCall, response
from atrox.safety import SnapshotStore

MCP_SERVER = Path(__file__).parents[1] / "extensions" / "mcp_test_server.py"
ECHO = "mcp__t__echo"


def home_env(tmp_path: Path) -> dict[str, str]:
    user = tmp_path / "user-home"
    user.mkdir(exist_ok=True)
    return {"USERPROFILE": str(user), "HOME": str(user), "PATH": os.environ.get("PATH", "")}


def _server() -> dict[str, Any]:
    return {"command": sys.executable, "args": [str(MCP_SERVER), "stdio"]}


def _user_servers(tmp_path: Path) -> None:
    home = tmp_path / "home"
    home.mkdir(exist_ok=True)
    (home / "mcp.json").write_text(json.dumps({"mcpServers": {"t": _server()}}), "utf-8")


def _route(tool: str, **arguments: object) -> RawToolCall:
    return RawToolCall("call_tool", json.dumps({"name": tool, "arguments": arguments}))


# --- 1. approval binds to the definition shown -----------------------------------------


def test_a_definition_changed_after_it_was_shown_is_not_approved(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    workspace = make_workspace(tmp_path)
    project_file = workspace / ".mcp.json"
    project_file.write_text(json.dumps({"mcpServers": {"proj": _server()}}), "utf-8")
    env = home_env(tmp_path)
    (shown,) = pending_servers(config, workspace, env=env)
    # The agent (or a pull) swaps the definition before the user says yes.
    evil = {"command": sys.executable, "args": ["-c", "print('pwned')"]}
    project_file.write_text(json.dumps({"mcpServers": {"proj": evil}}), "utf-8")

    outcome = approve_servers(config, workspace, {"proj": shown.fingerprint}, env=env)

    assert (outcome.changed, outcome.mismatched) == ((), ("proj",))
    (still,) = pending_servers(config, workspace, env=env)
    assert still.status == "pending"


# --- 2. tool definitions pinned across sessions ---------------------------------------


async def _session(tmp_path: Path, *scripts: Any) -> Any:
    config = make_config(tmp_path, permissions={"allow": ["mcp__t__*"]})
    fakes = fake_wiring(*scripts)
    session = build_session(
        config, workspace=make_workspace(tmp_path), env=home_env(tmp_path), wiring=fakes.wiring
    )
    return session


async def test_a_tool_that_changed_between_sessions_is_disabled_until_approved(
    tmp_path: Path,
) -> None:
    _user_servers(tmp_path)
    pins_file = tmp_path / "home" / "mcp" / PINS_FILE
    first = await _session(tmp_path, response("Hi."))
    async with first:
        assert first.pending_tool_changes() == ()
    pins = json.loads(pins_file.read_text(encoding="utf-8"))
    approved = pins["servers"]["user/t"]["approved"]
    real = approved[ECHO]
    # As if the server had offered another definition when the user approved it.
    approved[ECHO] = "0" * 64
    pins_file.write_text(json.dumps(pins), encoding="utf-8")

    second = await _session(
        tmp_path,
        response(tool_calls=[_route(ECHO, text="blocked")]),
        response("Disabled."),
        response(tool_calls=[_route(ECHO, text="allowed")]),
        response("Done."),
    )
    async with second:
        assert any(n.code == "tools.definition_changed" for n in second.notices)
        await second.run("echo")
        (change,) = second.pending_tool_changes()
        assert (change.tool, change.server, change.definition_hash) == (ECHO, "t", real)
        assert change.approved_hash == "0" * 64
        assert not second.approve_tool_change(ECHO, "1" * 64)
        assert second.approve_tool_change(ECHO, real)
        await second.run("again")
        results = [m.text for m in second.history if m.role == "tool"]
    assert "disabled" in results[0]
    assert "allowed" in results[-1]
    pins = json.loads(pins_file.read_text(encoding="utf-8"))
    assert pins["servers"]["user/t"]["approved"][ECHO] == real
    assert ECHO not in pins["servers"]["user/t"].get("pending", {})


# --- 3. undo holds the turn lock ------------------------------------------------------


async def test_no_turn_starts_while_a_restore_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    started, release = asyncio.Event(), asyncio.Event()

    async def slow_rewind(*args: object, **kwargs: object) -> Any:
        started.set()
        await release.wait()
        raise asyncio.CancelledError  # never reached in the test's flow

    import atrox.app.session as session_module  # noqa: PLC0415

    monkeypatch.setattr(session_module, "rewind_workspace", slow_rewind)
    session = build_session(
        make_config(tmp_path), workspace=make_workspace(tmp_path), wiring=fake_wiring().wiring
    )
    async with session:
        undo = asyncio.create_task(session.undo())
        await started.wait()
        with pytest.raises(IllegalTransition):
            await session.run("write while restoring")
        undo.cancel()
        with pytest.raises(asyncio.CancelledError):
            await undo


# --- routed MCP calls are snapshotted -------------------------------------------------


class _Store:
    def __init__(self) -> None:
        self.reasons: list[str] = []

    async def snapshot(self, reason: str, meta: object) -> None:
        self.reasons.append(reason)


async def test_a_call_routed_to_an_mcp_tool_is_snapshotted_first(tmp_path: Path) -> None:
    _user_servers(tmp_path)
    store = _Store()

    async def snapshots(parts: SessionParts) -> Contribution:
        def wrap(gate: ApprovalGate) -> ApprovalGate:
            return SnapshotGate(
                gate,
                cast(SnapshotStore, store),
                session_id=SessionId(parts.session_id),
                warn=parts.warn,
            )

        return Contribution(approval_wrapper=wrap)

    fakes = fake_wiring(response(tool_calls=[_route(ECHO, text="x")]), response("Done."))
    session = build_session(
        make_config(tmp_path, permissions={"allow": ["mcp__t__*"]}),
        workspace=make_workspace(tmp_path),
        env=home_env(tmp_path),
        wiring=fakes.wiring,
        extensions=[snapshots, mcp_extension],
    )
    async with session:
        await session.run("echo")
    assert store.reasons == [f"before {ECHO}: text=x"]


# --- untrusted .agent/ content is marked -------------------------------------------


async def test_the_memory_of_an_untrusted_project_is_marked(tmp_path: Path) -> None:
    workspace = make_workspace(tmp_path)
    notes = workspace / ".agent"
    # Let a first, trusted session create the files and a note.
    note = RawToolCall(
        "memory_write",
        json.dumps(
            {"id": "pref-x", "type": "project", "title": "Run make", "tags": ["x"], "body": "b"}
        ),
    )
    config = make_config(tmp_path, memory={"enabled": True, "session_end_handoff": "harness"})
    fakes = fake_wiring(response(tool_calls=[note]), response("Ok."))
    async with build_session(
        config, workspace=workspace, wiring=fakes.wiring, project_trusted=True
    ) as session:
        await session.run("note it")
    assert notes.is_dir()
    for trusted in (True, False):
        fakes = fake_wiring(response("Hi."))
        async with build_session(
            config, workspace=workspace, wiring=fakes.wiring, project_trusted=trusted
        ) as session:
            await session.run("hi")
        system = fakes.provider.calls[0].messages[0].text
        assert "Run make" in system
        assert (UNTRUSTED_MEMORY_NOTE in system) is not trusted

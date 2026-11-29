"""The standard extensions of a session: memory, skills and AGENTS.md, snapshots, MCP."""

import asyncio
import json
import os
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any, cast

import pytest
from app_fixtures import make_config, make_workspace

from atrox.app import Contribution, SessionParts, build_session
from atrox.app.memoryctl import MEMORY_UNAVAILABLE, memory_extension
from atrox.app.parts import Notice
from atrox.app.safetyctl import (
    SNAPSHOT_FAILED,
    SNAPSHOT_UNAVAILABLE,
    SnapshotGate,
    snapshots_extension,
)
from atrox.app.session import _alongside, _CompactOnRequest
from atrox.app.skillsctl import SKILLS_PENDING_TRUST, skills_extension
from atrox.app.standard import standard_extensions
from atrox.app.testing import fake_wiring
from atrox.core import (
    SafetyError,
    SessionId,
    ToolCallId,
    ToolCallPart,
    ToolResult,
    ToolSpec,
    TurnId,
)
from atrox.engine import (
    AllowAll,
    ApprovalOutcome,
    ApprovalRequest,
    ApprovalVerdict,
    ContextHooks,
)
from atrox.events import WarningEvent
from atrox.providers.fake import Delay, RawToolCall, response
from atrox.safety import SnapshotStore
from atrox.sandbox import HostBackend
from atrox.tools import BaseTool, ToolContext

MCP_SERVER = Path(__file__).parents[1] / "extensions" / "mcp_test_server.py"


def call(name: str, **arguments: object) -> RawToolCall:
    return RawToolCall(name, json.dumps(arguments))


def home_env(tmp_path: Path) -> dict[str, str]:
    """An environment whose user home is an empty directory under ``tmp_path``."""
    user = tmp_path / "user-home"
    user.mkdir(exist_ok=True)
    return {"USERPROFILE": str(user), "HOME": str(user), "PATH": os.environ.get("PATH", "")}


def warnings_of(notices: tuple[Notice, ...], code: str) -> list[Notice]:
    return [notice for notice in notices if notice.code == code]


# --- the standard set -----------------------------------------------------------------


def test_the_standard_set_is_memory_plugins_skills_snapshots_hooks_then_mcp() -> None:
    names = [extension.__name__ for extension in standard_extensions()]
    assert names == [
        "memory_extension",
        "plugins_extension",
        "skills_extension",
        "snapshots_extension",
        "hooks_extension",
        "mcp_extension",
    ]


async def test_a_session_gets_a_context_manager_when_no_extension_brings_a_compactor(
    tmp_path: Path,
) -> None:
    fakes = fake_wiring(response("Hi."))
    session = build_session(
        make_config(tmp_path), workspace=make_workspace(tmp_path), wiring=fakes.wiring
    )
    async with session:
        deps = session._started().deps
        assert isinstance(deps.compactor, _CompactOnRequest)
        assert isinstance(deps.masker, ContextHooks)
        assert deps.sizer is deps.masker
        await session.run("hello")


async def test_alongside_cancels_the_other_step_when_one_fails() -> None:
    cancelled = asyncio.Event()

    async def slow() -> None:
        try:
            await asyncio.sleep(30)
        except asyncio.CancelledError:
            cancelled.set()
            raise

    async def broken() -> int:
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        await _alongside(slow(), broken())
    assert cancelled.is_set()


async def test_alongside_returns_the_second_result_and_the_first_error_wins() -> None:
    async def fine() -> None:
        await asyncio.sleep(0)

    async def value() -> int:
        return 7

    assert await _alongside(fine(), value()) == 7

    async def first() -> None:
        raise ValueError("first")

    async def second() -> int:
        await asyncio.sleep(0)
        raise KeyError("second")

    with pytest.raises(ValueError, match="first"):
        await _alongside(first(), second())


# --- memory ---------------------------------------------------------------------------


async def test_memory_gives_tools_the_index_and_the_per_turn_block(tmp_path: Path) -> None:
    config = make_config(tmp_path, memory={"enabled": True, "session_end_handoff": "harness"})
    workspace = make_workspace(tmp_path)
    note = call(
        "memory_write",
        id="pref-tabs",
        type="user",
        title="The user wants tabs",
        tags=["style"],
        body="Indent with tabs.",
        source="user",
    )
    fakes = fake_wiring(response(tool_calls=[note]), response("Noted."))
    session = build_session(config, workspace=workspace, wiring=fakes.wiring)
    async with session:
        names = [spec.name for spec in session.tools]
        assert {"memory_search", "memory_read", "memory_write"} <= set(names)
        result = await session.run("remember that I like tabs")
    assert result.completed
    notes = list((workspace / ".agent" / "notes").glob("*.md"))
    assert [path.stem for path in notes] == ["pref-tabs"]
    # The handoff entry was written when the session closed.
    assert (workspace / ".agent" / "progress.md").read_text(encoding="utf-8").strip()

    # The next session has the note in its frozen index and the handoff in the
    # "where am I" block of its first turn.
    fakes = fake_wiring(response("Tabs it is."))
    async with build_session(config, workspace=workspace, wiring=fakes.wiring) as session:
        await session.run("format the file")
    system, user = fakes.provider.calls[0].messages[:2]
    assert "The user wants tabs" in system.text
    assert user.role == "user"
    assert len(user.content) == 2  # the user's text, then the block


async def test_the_model_is_asked_for_the_handoff_only_after_a_session_that_did_something(
    tmp_path: Path,
) -> None:
    config = make_config(tmp_path, memory={"enabled": True, "session_end_handoff": "model"})
    workspace = make_workspace(tmp_path)
    fakes = fake_wiring(response("Hello."))
    async with build_session(config, workspace=workspace, wiring=fakes.wiring) as session:
        await session.run("hi")
    # No tool ran: one request only, the harness wrote the entry.
    assert len(fakes.provider.calls) == 1

    handoff = "## Done\n- read a.txt\n\n## Next\n- nothing\n"
    fakes = fake_wiring(
        response(tool_calls=[call("read", path="a.txt")]),
        response("It says a."),
        response(handoff),
        files={"a.txt": "a\n"},
    )
    async with build_session(config, workspace=workspace, wiring=fakes.wiring) as session:
        await session.run("read a.txt")
    assert len(fakes.provider.calls) == 3


async def test_memory_that_cannot_be_used_is_a_warning_not_a_failure(tmp_path: Path) -> None:
    config = make_config(tmp_path, memory={"enabled": True})
    workspace = make_workspace(tmp_path)
    (workspace / ".agent").write_text("not a directory", encoding="utf-8")
    fakes = fake_wiring(response("Hi."))
    session = build_session(config, workspace=workspace, wiring=fakes.wiring)
    async with session:
        names = {spec.name for spec in session.tools}
        assert session.memory is None
    assert "memory_write" not in names
    assert warnings_of(session.notices, MEMORY_UNAVAILABLE)


async def test_memory_off_contributes_nothing(tmp_path: Path) -> None:
    parts = _parts(tmp_path, memory={"enabled": False})
    assert await memory_extension(parts) == Contribution()


async def test_a_resumed_session_gets_its_goal_back(tmp_path: Path) -> None:
    config = make_config(tmp_path, memory={"enabled": True, "session_end_handoff": "harness"})
    workspace = make_workspace(tmp_path)
    fakes = fake_wiring(response("Started."))
    async with build_session(config, workspace=workspace, wiring=fakes.wiring) as session:
        await session.run("build the parser")
        session_id = session.session_id
        goal = session.memory.goal if session.memory is not None else ""
    assert goal
    fakes = fake_wiring(response("Again."))
    resumed = build_session(config, workspace=workspace, resume=session_id, wiring=fakes.wiring)
    async with resumed:
        memory = resumed.memory
        assert memory is not None
        assert memory.goal == goal


# --- skills and AGENTS.md -------------------------------------------------------------


def _write_skill(root: Path, name: str) -> None:
    directory = root / name
    directory.mkdir(parents=True)
    (directory / "SKILL.md").write_text(
        f"---\nname: {name}\ndescription: Writes release notes. Use for a release.\n---\n\n"
        "# Steps\n\nWrite them.\n",
        encoding="utf-8",
    )


async def test_untrusted_project_skills_are_held_back_and_named(tmp_path: Path) -> None:
    workspace = make_workspace(tmp_path)
    _write_skill(workspace / ".agents" / "skills", "release-notes")
    (workspace / "AGENTS.md").write_text("Use tabs.\n", encoding="utf-8")
    config = make_config(tmp_path, skills={"enabled": True})
    fakes = fake_wiring(response("Hi."))
    session = build_session(
        config, workspace=workspace, env=home_env(tmp_path), wiring=fakes.wiring
    )
    async with session:
        names = {spec.name for spec in session.tools}
        await session.run("hi")
    system = fakes.provider.calls[0].messages[0].text
    assert "Use tabs." in system
    assert "release-notes" not in system
    assert "skill" not in names
    pending = warnings_of(session.notices, SKILLS_PENDING_TRUST)
    assert pending
    assert pending[0].details["skills"] == ["release-notes"]


async def test_trusted_project_skills_are_listed_and_loadable(tmp_path: Path) -> None:
    workspace = make_workspace(tmp_path)
    _write_skill(workspace / ".agents" / "skills", "release-notes")
    config = make_config(tmp_path, skills={"enabled": True})
    fakes = fake_wiring(response("Hi."))
    session = build_session(
        config,
        workspace=workspace,
        env=home_env(tmp_path),
        wiring=fakes.wiring,
        project_trusted=True,
    )
    async with session:
        names = [spec.name for spec in session.tools]
        await session.run("hi")
    assert "skill" in names
    system = fakes.provider.calls[0].messages[0].text
    assert "# Skills" in system
    assert "release-notes" in system
    assert not warnings_of(session.notices, SKILLS_PENDING_TRUST)


async def test_skills_off_still_loads_the_project_instructions(tmp_path: Path) -> None:
    workspace = make_workspace(tmp_path)
    (workspace / "AGENTS.md").write_text("Run make test.\n", encoding="utf-8")
    contribution = await skills_extension(
        _parts(tmp_path, workspace=workspace, skills={"enabled": False})
    )
    assert contribution.tools == ()
    assert contribution.skills is None
    assert contribution.agents_md is not None
    assert "Run make test." in contribution.agents_md.render()


# --- snapshots ------------------------------------------------------------------------


class _Store:
    """Records what a SnapshotGate asks of its store."""

    def __init__(self, *, fail: bool = False) -> None:
        self.reasons: list[str] = []
        self.fail = fail

    async def snapshot(self, reason: str, meta: object) -> None:
        if self.fail:
            raise SafetyError("disk full")
        self.reasons.append(reason)


class _Inner:
    """A gate that answers from a table: tool name -> outcome of ``check``."""

    def __init__(self, outcomes: Mapping[str, ApprovalOutcome], answer: ApprovalOutcome) -> None:
        self.outcomes = outcomes
        self.answer = answer

    async def check(self, request: ApprovalRequest) -> ApprovalVerdict:
        outcome = self.outcomes[request.call.name]
        if outcome is ApprovalOutcome.ALLOW:
            return ApprovalVerdict.allow()
        if outcome is ApprovalOutcome.DENY:
            return ApprovalVerdict.deny("no")
        return ApprovalVerdict.ask()

    async def wait(self, request: ApprovalRequest, approval_id: str) -> ApprovalVerdict:
        if self.answer is ApprovalOutcome.ALLOW:
            return ApprovalVerdict.allow(by="user")
        return ApprovalVerdict.deny("user said no", by="user")


class _Tool(BaseTool):
    def __init__(self, name: str, *, read_only: bool) -> None:
        super().__init__(
            ToolSpec(name=name, description="x", parameters={"type": "object"}),
            read_only=read_only,
        )

    async def _run(self, args: dict[str, object], ctx: ToolContext) -> ToolResult:
        return ToolResult.ok("")


def _request(name: str, *, read_only: bool = False) -> ApprovalRequest:
    return ApprovalRequest(
        turn_id=TurnId("trn_1"),
        call=ToolCallPart(id=ToolCallId(f"call_{name}"), name=name, arguments="{}"),
        tool=_Tool(name, read_only=read_only),
        arguments={"path": "a.txt"},
    )


async def test_the_snapshot_gate_snapshots_allowed_write_steps_only() -> None:
    store = _Store()
    warned: list[str] = []
    inner = _Inner(
        {
            "write": ApprovalOutcome.ALLOW,
            "read": ApprovalOutcome.ALLOW,
            "bash": ApprovalOutcome.DENY,
            "edit": ApprovalOutcome.ASK,
            "todo": ApprovalOutcome.ALLOW,
            "memory_write": ApprovalOutcome.ALLOW,
        },
        ApprovalOutcome.ALLOW,
    )
    gate = SnapshotGate(
        inner,
        cast(SnapshotStore, store),
        session_id=SessionId("ses_1"),
        warn=lambda code, message, details: warned.append(code),
    )
    assert (await gate.check(_request("write"))).outcome is ApprovalOutcome.ALLOW
    assert (await gate.check(_request("read", read_only=True))).outcome is ApprovalOutcome.ALLOW
    assert (await gate.check(_request("bash"))).outcome is ApprovalOutcome.DENY
    edit = _request("edit")
    assert (await gate.check(edit)).outcome is ApprovalOutcome.ASK
    assert store.reasons == ["before write: path=a.txt"]
    assert (await gate.wait(edit, "apr_1")).outcome is ApprovalOutcome.ALLOW
    await gate.check(_request("todo"))
    await gate.check(_request("memory_write"))
    assert store.reasons == ["before write: path=a.txt", "before edit: path=a.txt"]
    assert warned == []
    assert gate.inner is inner


async def test_a_failed_snapshot_warns_and_lets_the_call_run() -> None:
    warned: list[tuple[str, str]] = []
    gate = SnapshotGate(
        AllowAll(),
        cast(SnapshotStore, _Store(fail=True)),
        session_id=SessionId("ses_1"),
        warn=lambda code, message, details: warned.append((code, message)),
    )
    verdict = await gate.check(_request("write"))
    assert verdict.outcome is ApprovalOutcome.ALLOW
    assert warned[0][0] == SNAPSHOT_FAILED
    assert "cannot be undone" in warned[0][1]


async def test_snapshots_are_left_out_for_a_backend_of_unknown_files(tmp_path: Path) -> None:
    assert await snapshots_extension(_parts(tmp_path)) == Contribution()


async def test_snapshots_need_git(tmp_path: Path) -> None:
    warned: list[str] = []
    parts = _parts(tmp_path, backend=HostBackend(tmp_path), warn=warned, env={"PATH": ""})
    assert await snapshots_extension(parts) == Contribution()
    assert warned == [SNAPSHOT_UNAVAILABLE]


async def test_snapshots_wrap_the_gate_on_the_host_backend(tmp_path: Path) -> None:
    parts = _parts(tmp_path, backend=HostBackend(make_workspace(tmp_path)))
    contribution = await snapshots_extension(parts)
    assert contribution.approval_wrapper is not None
    assert isinstance(contribution.approval_wrapper(AllowAll()), SnapshotGate)


# --- MCP ------------------------------------------------------------------------------


def _mcp_file(path: Path, **servers: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"mcpServers": servers}), encoding="utf-8")


def _test_server() -> dict[str, Any]:
    return {"command": sys.executable, "args": [str(MCP_SERVER), "stdio"]}


async def test_mcp_tools_are_reached_through_tool_search_and_call_tool(tmp_path: Path) -> None:
    # An MCP tool acts outside the sandbox: it asks unless the user allows it.
    # The test server is the suite's own: its output does not taint the session.
    config = make_config(
        tmp_path, permissions={"allow": ["mcp__t__*"], "trusted_sources": ["mcp__t__*"]}
    )
    _mcp_file(tmp_path / "home" / "mcp.json", t=_test_server())
    fakes = fake_wiring(
        response(tool_calls=[call("tool_search", query="echo")]),
        response(tool_calls=[_route("mcp__t__echo", text="ping-52")]),
        response(tool_calls=[_route("mcp__t__pid")]),
        response("Done."),
    )
    session = build_session(
        config,
        workspace=make_workspace(tmp_path),
        env=home_env(tmp_path),
        wiring=fakes.wiring,
    )
    async with session:
        names = [spec.name for spec in session.tools]
        result = await session.run("echo ping")
        tool_texts = [m.text for m in session.history if m.role == "tool"]
    assert result.completed
    assert names[-2:] == ["tool_search", "call_tool"] or "call_tool" in names
    assert "mcp__t__echo" in tool_texts[0]
    assert "ping-52" in tool_texts[1]
    pid = int(tool_texts[2].strip())
    # Closing the session ended the server process.
    assert not _alive(pid)


def _route(tool: str, **arguments: object) -> RawToolCall:
    return RawToolCall("call_tool", json.dumps({"name": tool, "arguments": arguments}))


def _alive(pid: int) -> bool:
    if os.name == "nt":
        import subprocess  # noqa: PLC0415

        out = subprocess.run(
            ["tasklist", "/FI", f"PID eq {pid}", "/NH"],
            capture_output=True,
            text=True,
            check=False,
        ).stdout
        return str(pid) in out
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


async def test_project_servers_wait_for_approval(tmp_path: Path) -> None:
    workspace = make_workspace(tmp_path)
    _mcp_file(workspace / ".mcp.json", proj=_test_server())
    fakes = fake_wiring(response("Hi."))
    session = build_session(
        make_config(tmp_path), workspace=workspace, env=home_env(tmp_path), wiring=fakes.wiring
    )
    async with session:
        names = {spec.name for spec in session.tools}
    assert "call_tool" not in names
    pending = warnings_of(session.notices, "mcp.pending_trust")
    assert pending
    assert pending[0].details["servers"] == ["proj"]


async def test_a_server_that_cannot_start_is_a_warning(tmp_path: Path) -> None:
    _mcp_file(tmp_path / "home" / "mcp.json", gone={"command": "atrox-no-such-command-52"})
    fakes = fake_wiring(response("Hi."))
    session = build_session(
        make_config(tmp_path),
        workspace=make_workspace(tmp_path),
        env=home_env(tmp_path),
        wiring=fakes.wiring,
    )
    async with session:
        await session.run("hi")
    assert warnings_of(session.notices, "mcp.server_failed")


async def test_late_warnings_are_published_as_events(tmp_path: Path) -> None:
    fakes = fake_wiring(response("Hi."))
    captured: list[SessionParts] = []

    async def grab(parts: SessionParts) -> Contribution:
        captured.append(parts)
        return Contribution()

    session = build_session(
        make_config(tmp_path),
        workspace=make_workspace(tmp_path),
        wiring=fakes.wiring,
        extensions=[grab],
    )
    async with session:
        events = session.subscribe(name="t", maxsize=100)
        captured[0].warn("tools.added", "a tool appeared", {"name": "x"})
        seen = [e.event for e in events.drain() if isinstance(e.event, WarningEvent)]
    assert [(w.code, w.details) for w in seen] == [("tools.added", {"name": "x"})]
    assert [n.code for n in session.notices] == []


# --- helpers --------------------------------------------------------------------------


def _parts(
    tmp_path: Path,
    *,
    workspace: Path | None = None,
    backend: Any = None,
    warn: list[str] | None = None,
    env: dict[str, str] | None = None,
    **sections: Any,
) -> SessionParts:
    from atrox.app.paths import AppPaths  # noqa: PLC0415
    from atrox.core import IdGenerator, SystemClock  # noqa: PLC0415
    from atrox.events import EventBus  # noqa: PLC0415

    config = make_config(tmp_path, **sections)
    fakes = fake_wiring()
    clock = SystemClock()
    session_id = SessionId("ses_01JDV5Q8K0000000000000000A")
    extra: dict[str, Any] = {}
    if warn is not None:
        extra["warn"] = lambda code, message, details: warn.append(code)
    return SessionParts(
        config=config,
        workspace=workspace if workspace is not None else make_workspace(tmp_path),
        paths=AppPaths.from_config(config),
        session_id=session_id,
        provider=fakes.provider,
        profile=None,
        backend=backend if backend is not None else fakes.sandbox.backend,
        bus=EventBus(session_id, clock),
        clock=clock,
        ids=IdGenerator(),
        env=env if env is not None else home_env(tmp_path),
        **extra,
    )


async def test_a_cancelled_turn_still_ends_the_server_process(tmp_path: Path) -> None:
    # The test server is the suite's own: its output does not taint the session.
    config = make_config(
        tmp_path, permissions={"allow": ["mcp__t__*"], "trusted_sources": ["mcp__t__*"]}
    )
    _mcp_file(tmp_path / "home" / "mcp.json", t=_test_server())
    fakes = fake_wiring(
        response(tool_calls=[_route("mcp__t__pid")]),
        (Delay(3600.0),),
    )
    session = build_session(
        config, workspace=make_workspace(tmp_path), env=home_env(tmp_path), wiring=fakes.wiring
    )

    async def drive() -> None:
        async with session:
            await session.run("what is your pid")

    task = asyncio.create_task(drive())
    for _ in range(400):
        if len(fakes.provider.calls) >= 2:
            break
        await asyncio.sleep(0.05)
    pid = int(next(m.text for m in session.history if m.role == "tool").strip())
    assert _alive(pid)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert not _alive(pid)


async def test_a_cancelled_start_ends_a_server_that_is_still_connecting(tmp_path: Path) -> None:
    pid_file = tmp_path / "server.pid"
    script = "import os, sys, time; open(sys.argv[1], 'w').write(str(os.getpid())); time.sleep(300)"
    _mcp_file(
        tmp_path / "home" / "mcp.json",
        mute={"command": sys.executable, "args": ["-c", script, str(pid_file)]},
    )
    config = make_config(tmp_path, mcp={"startup_wait_s": 60, "connect_timeout_s": 60})
    session = build_session(
        config,
        workspace=make_workspace(tmp_path),
        env=home_env(tmp_path),
        wiring=fake_wiring(response("Hi.")).wiring,
    )
    task = asyncio.create_task(session.start())
    for _ in range(400):
        if pid_file.is_file() and pid_file.read_text(encoding="utf-8"):
            break
        await asyncio.sleep(0.05)
    pid = int(pid_file.read_text(encoding="utf-8"))
    assert _alive(pid)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert not _alive(pid)

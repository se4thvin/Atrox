"""The controls a front end's slash commands use: compact, undo, snapshots, MCP, memory,
skills and trust (``Session.compact_now`` ... ``Session.trust_project``)."""

import asyncio
import json
import os
import sys
from pathlib import Path

import pytest
from app_fixtures import make_config, make_workspace

from atrox.app import AppPaths, Contribution, SessionParts, TrustState, TrustStore, build_session
from atrox.app.parts import SkillsSummary
from atrox.app.safetyctl import open_snapshot_store
from atrox.app.session import _CompactOnRequest
from atrox.app.testing import fake_wiring
from atrox.app.trust import fingerprint, read_project_config
from atrox.core import AtroxError, IllegalTransition, NothingToUndo, SessionId
from atrox.engine import CompactionRequest, CompactionResult
from atrox.providers.fake import Delay, RawToolCall, response
from atrox.safety import SnapshotMeta

MCP_SERVER = Path(__file__).parents[1] / "extensions" / "mcp_test_server.py"


def home_env(tmp_path: Path) -> dict[str, str]:
    user = tmp_path / "user-home"
    user.mkdir(exist_ok=True)
    return {"USERPROFILE": str(user), "HOME": str(user), "PATH": os.environ.get("PATH", "")}


class _Compactor:
    """Never due on its own; records what it was asked to compact."""

    def __init__(self) -> None:
        self.requests: list[CompactionRequest] = []

    def due(self, history_tokens: int, history_budget_tokens: int) -> bool:
        return False

    async def compact(self, request: CompactionRequest) -> CompactionResult | None:
        self.requests.append(request)
        return None


def test_a_compaction_request_is_due_once() -> None:
    inner = _Compactor()
    wrapper = _CompactOnRequest(inner)
    assert not wrapper.due(10, 100)
    wrapper.request()
    wrapper.request()
    assert wrapper.due(10, 100)
    assert not wrapper.due(10, 100)


async def test_compact_now_compacts_at_the_next_safe_point(tmp_path: Path) -> None:
    compactor = _Compactor()

    async def bring(parts: SessionParts) -> Contribution:
        return Contribution(compactor=compactor)

    fakes = fake_wiring(response("One."), response("Two."))
    session = build_session(
        make_config(tmp_path),
        workspace=make_workspace(tmp_path),
        wiring=fakes.wiring,
        extensions=[bring],
    )
    with pytest.raises(IllegalTransition):
        session.compact_now()
    async with session:
        await session.run("first")
        assert compactor.requests == []
        assert session.compact_now()
        await session.run("second")
    assert len(compactor.requests) == 1
    assert compactor.requests[0].trigger == "threshold"


async def test_undo_rewind_and_snapshots(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    workspace = make_workspace(tmp_path)
    target = workspace / "a.txt"
    store = open_snapshot_store(config, workspace)
    meta = SnapshotMeta(session_id=SessionId("ses_01JDV5Q8K0000000000000000A"))
    target.write_text("one\n", encoding="utf-8")
    await store.snapshot("before write: a.txt", meta)
    target.write_text("two\n", encoding="utf-8")
    await store.snapshot("before edit: a.txt", meta)
    target.write_text("three\n", encoding="utf-8")

    session = build_session(config, workspace=workspace, wiring=fake_wiring().wiring)
    async with session:
        overview = await session.snapshots()
        assert len(overview.undoable) == 2
        outcome = await session.undo()
        assert target.read_text(encoding="utf-8") == "two\n"
        assert outcome.restored.reason == "before edit: a.txt"
        assert outcome.audit_problem is None
        with pytest.raises(NothingToUndo):
            await session.rewind(5)
        await session.rewind(1)
        assert target.read_text(encoding="utf-8") == "one\n"


async def test_undo_waits_for_no_turn(tmp_path: Path) -> None:
    fakes = fake_wiring((Delay(3600.0),))
    session = build_session(
        make_config(tmp_path), workspace=make_workspace(tmp_path), wiring=fakes.wiring
    )
    async with session:
        turn = asyncio.create_task(session.run("think"))
        for _ in range(400):
            if fakes.provider.calls:
                break
            await asyncio.sleep(0.005)
        with pytest.raises(AtroxError, match="turn is running"):
            await session.undo()
        session.interrupt()
        await turn


async def test_mcp_status_memory_and_skills(tmp_path: Path) -> None:
    home = tmp_path / "home"
    home.mkdir()
    (home / "mcp.json").write_text(
        json.dumps(
            {"mcpServers": {"t": {"command": sys.executable, "args": [str(MCP_SERVER), "stdio"]}}}
        ),
        encoding="utf-8",
    )
    workspace = make_workspace(tmp_path)
    skill = workspace / ".agents" / "skills" / "theirs"
    skill.mkdir(parents=True)
    (skill / "SKILL.md").write_text(
        "---\nname: theirs\ndescription: Does it. Use for it.\n---\n\nBody.\n", "utf-8"
    )
    config = make_config(tmp_path, memory={"enabled": True}, skills={"enabled": True})
    session = build_session(
        config, workspace=workspace, env=home_env(tmp_path), wiring=fake_wiring().wiring
    )
    async with session:
        (server,) = session.mcp_status()
        assert (server.name, server.state) == ("t", "ready")
        assert server.tools > 3
        memory = await session.memory_overview()
        assert memory.exists
        assert memory.notes == 0
        assert session.skills_overview() == SkillsSummary(pending_trust=("theirs",))


async def test_without_extensions_the_overviews_are_empty(tmp_path: Path) -> None:
    session = build_session(
        make_config(tmp_path),
        workspace=make_workspace(tmp_path),
        wiring=fake_wiring().wiring,
        extensions=[],
    )
    async with session:
        assert session.mcp_status() == ()
        assert session.skills_overview() == SkillsSummary()
        assert not (await session.memory_overview()).exists


async def test_trust_actions(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    workspace = make_workspace(tmp_path)
    (workspace / ".mcp.json").write_text(
        json.dumps({"mcpServers": {"proj": {"command": sys.executable}}}), "utf-8"
    )
    session = build_session(
        config, workspace=workspace, env=home_env(tmp_path), wiring=fake_wiring().wiring
    )
    async with session:
        (row,) = await session.pending_mcp_servers()
        refused = await session.approve_mcp_servers({"proj": "0" * 64})
        assert (refused.changed, refused.mismatched) == ((), ("proj",))
        approved = await session.approve_mcp_servers({"proj": row.fingerprint})
        assert approved.changed == ("proj",)
        revoked = await session.revoke_mcp_servers(everything=True)
        assert revoked.changed == ("proj",)

        entry = await session.trust_project()
        store = TrustStore(AppPaths.from_config(config).trust_file)
        state = store.state(workspace.resolve(), fingerprint(read_project_config(workspace)))
        assert state is TrustState.TRUSTED
        assert entry.path
        assert await session.revoke_project_trust()
        assert not await session.revoke_project_trust()


async def test_queued_messages_run_as_follow_up_turns_in_order(tmp_path: Path) -> None:
    fakes = fake_wiring(response("One."), response("Two."), response("Three."))
    session = build_session(
        make_config(tmp_path), workspace=make_workspace(tmp_path), wiring=fakes.wiring
    )
    async with session:
        second = session.queue("second")
        dropped = session.queue("never")
        third = session.queue("third")
        assert [m.text for m in session.queued()] == ["second", "never", "third"]
        assert session.withdraw(dropped.id)
        assert not session.withdraw(dropped.id)
        assert second.id != third.id
        result = await session.run("first")
        assert session.queued() == ()
        users = [m.text for m in session.history if m.role == "user"]
    assert result.completed
    assert result.text == "Three."
    assert session.last_result is result
    assert users == ["first", "second", "third"]
    assert len(fakes.provider.calls) == 3


async def test_queued_messages_wait_after_a_turn_that_did_not_complete(tmp_path: Path) -> None:
    looping = response(tool_calls=[RawToolCall("read", '{"path": "a.txt"}')])
    fakes = fake_wiring(looping, *(response("Later.") for _ in range(4)), files={"a.txt": "a\n"})
    session = build_session(
        make_config(tmp_path, engine={"max_steps": 1}),
        workspace=make_workspace(tmp_path),
        wiring=fakes.wiring,
    )
    async with session:
        session.queue("next")
        result = await session.run("loop")
        assert not result.completed
        assert [m.text for m in session.queued()] == ["next"]
        again = await session.run("go on")
        assert again.completed
        assert session.queued() == ()

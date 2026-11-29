"""The ``explore`` tool in an app session: wiring, policy, stored child sessions."""

import dataclasses
import json
from pathlib import Path

import pytest
from app_fixtures import make_config, make_workspace, trace_events

from atrox.app import build_session, fork_session, latest_session, list_sessions
from atrox.app.paths import AppPaths
from atrox.app.testing import fake_wiring
from atrox.core import SessionError, ToolMessage
from atrox.engine import EXPLORE_TOOL_NAME, SessionStore
from atrox.events import SubagentEnded, SubagentEvent, SubagentStarted, ToolCallDenied, decode
from atrox.providers.fake import RawToolCall, response
from atrox.sandbox import HostBackend

REPORT = "## Answer\nIt is in app.py.\n\n## Evidence\n- `app.py:1` - the constant"


def call(name: str, **arguments: object) -> RawToolCall:
    return RawToolCall(name, json.dumps(arguments))


async def test_a_session_has_explore_and_its_child_goes_through_the_policy(
    tmp_path: Path,
) -> None:
    config = make_config(tmp_path, permissions={"mode": "plan"})
    workspace = make_workspace(tmp_path)
    fakes = fake_wiring(
        response(tool_calls=[call("explore", task="Where is LIMIT defined?")]),
        response(
            tool_calls=[
                call("grep", pattern="LIMIT"),
                call("bash", command="ls"),
                call("bash", command="touch x"),
            ]
        ),
        response(REPORT),
        response("LIMIT is in app.py."),
        files={"app.py": "LIMIT = 3\n"},
    )
    session = build_session(config, workspace=workspace, wiring=fakes.wiring)
    async with session:
        assert EXPLORE_TOOL_NAME in [spec.name for spec in session.tools]
        result = await session.run("where is LIMIT?")
        parent = session.session_id

    assert result.text == "LIMIT is in app.py."
    (report,) = [m for m in session.history if isinstance(m, ToolMessage)]
    assert report.text.startswith(REPORT)
    traced = [envelope.event for envelope in trace_events(tmp_path / "home", parent)]
    (started,) = [e for e in traced if isinstance(e, SubagentStarted)]
    (ended,) = [e for e in traced if isinstance(e, SubagentEnded)]
    assert ended.reason == "completed"
    assert ended.tool_calls == 2  # grep and the read-only `ls`; `touch` was refused
    child = [decode(json.dumps(e.envelope)).event for e in traced if isinstance(e, SubagentEvent)]
    (denied,) = [e for e in child if isinstance(e, ToolCallDenied)]
    assert denied.rule == "explore.read_only_command"
    # Plan mode lets the read-only tools of the helper run, `bash` included.
    assert not fakes.sandbox.backend.files.get("/workspace/x")

    paths = AppPaths.from_config(config)
    header = SessionStore(paths.sessions).header(started.child_session_id)
    assert (header.parent_session_id, header.parent_relation) == (parent, "subagent")
    # The child is not what "continue the latest session" picks, and is not listed.
    assert latest_session(paths, workspace) == parent
    assert [s.session_id for s in list_sessions(paths)] == [parent]
    listed = list_sessions(paths, subagents=True)
    assert {s.session_id for s in listed} == {parent, started.child_session_id}
    child_summary = next(s for s in listed if s.session_id == started.child_session_id)
    assert child_summary.parent_relation == "subagent"

    resumed = build_session(
        config, workspace=workspace, wiring=fake_wiring().wiring, resume=started.child_session_id
    )
    with pytest.raises(SessionError, match="subagent"):
        await resumed.start()
    await resumed.close()


async def test_explore_can_be_switched_off(tmp_path: Path) -> None:
    config = make_config(tmp_path, explore={"enabled": False})
    session = build_session(
        config, workspace=make_workspace(tmp_path), wiring=fake_wiring(response("hi")).wiring
    )
    async with session:
        assert EXPLORE_TOOL_NAME not in [spec.name for spec in session.tools]


async def test_on_the_host_backend_the_helper_gets_no_shell(tmp_path: Path) -> None:
    workspace = make_workspace(tmp_path)
    fakes = fake_wiring(
        response(tool_calls=[call("explore", task="Where is LIMIT?")]),
        response(REPORT),
        response("done"),
    )
    wiring = dataclasses.replace(fakes.wiring, backend=HostBackend(workspace))
    session = build_session(make_config(tmp_path), workspace=workspace, wiring=wiring)
    async with session:
        await session.run("where is LIMIT?")

    child_request = fakes.provider.calls[1]
    assert [spec.name for spec in child_request.tools] == ["read", "grep", "glob"]


async def test_a_subagent_session_cannot_be_forked(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    fakes = fake_wiring(
        response(tool_calls=[call("explore", task="x")]), response(REPORT), response("done")
    )
    session = build_session(config, workspace=make_workspace(tmp_path), wiring=fakes.wiring)
    async with session:
        await session.run("go")
    paths = AppPaths.from_config(config)
    (child,) = [s for s in list_sessions(paths, subagents=True) if s.parent_relation]

    with pytest.raises(SessionError, match="cannot be forked"):
        fork_session(paths, child.session_id)

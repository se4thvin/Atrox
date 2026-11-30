"""The composition root: wiring, lifecycle, notices, resume, and failure handling."""

import asyncio
import json
from collections.abc import Callable
from dataclasses import fields
from pathlib import Path

import pytest
from app_fixtures import (
    MODEL,
    make_config,
    make_workspace,
    trace_events,
    types,
)

from atrox.app import (
    SESSION_TRANSITIONS,
    Contribution,
    ServerProber,
    Session,
    SessionParts,
    SessionState,
    Wiring,
    build_session,
    resume_seq,
)
from atrox.app.session import _profile_context
from atrox.app.testing import FakeDocker, fake_wiring, fixed_prober
from atrox.core import (
    ConfigError,
    ContextConfig,
    FakeClock,
    FileLockedError,
    IgnoredSetting,
    IllegalTransition,
    ProviderConfig,
    ProviderError,
    ProviderUnavailable,
    SandboxError,
    SessionError,
    SessionId,
    StateMachine,
    ToolMessage,
    ToolResult,
    ToolsConfig,
    ToolSpec,
)
from atrox.core.testing import assert_transition_table
from atrox.engine import ApprovalRequest, ApprovalVerdict, LoopState
from atrox.events import (
    SessionEnded,
    SessionStarted,
    StateChanged,
    ToolCallDenied,
    TurnEnded,
    WarningEvent,
    encode,
)
from atrox.providers import GENERIC, QWEN3
from atrox.providers.fake import Delay, RawToolCall, response
from atrox.providers.health import ModelInfo, ServerProbe
from atrox.sandbox import DockerBackend, ExecResult, HostBackend
from atrox.sandbox.fake import ScriptedProcessRunner, fake_result
from atrox.tools import BaseTool, ToolContext, ToolLimits
from atrox.tracing import Tracer


def call(name: str, **arguments: object) -> RawToolCall:
    return RawToolCall(name, json.dumps(arguments))


class EchoTool(BaseTool):
    def __init__(self) -> None:
        super().__init__(_spec("echo"), read_only=True)

    async def _run(self, args: dict[str, object], ctx: ToolContext) -> ToolResult:
        return ToolResult.ok(f"echo: {args.get('value', '')}")


def _spec(name: str) -> ToolSpec:
    return ToolSpec(
        name=name,
        description="Echo a value.",
        parameters={"type": "object", "properties": {"value": {"type": "string"}}},
    )


class DenyBash:
    """An approval gate that denies every ``bash`` call."""

    async def check(self, request: ApprovalRequest) -> ApprovalVerdict:
        if request.call.name == "bash":
            return ApprovalVerdict.deny("no shell here", rule="test")
        return ApprovalVerdict.allow(rule="test")

    async def wait(self, request: ApprovalRequest, approval_id: str) -> ApprovalVerdict:
        raise AssertionError("nothing asks")


def state_of(session: Session) -> SessionState:
    """Read the state through a call, so mypy does not narrow it between asserts."""
    return session.state


# --- lifecycle ------------------------------------------------------------------------


def test_session_transition_table() -> None:
    def machine() -> StateMachine[SessionState]:
        return StateMachine(SessionState.NEW, SESSION_TRANSITIONS, name="session")

    assert_transition_table(machine, SESSION_TRANSITIONS)
    assert [s for s in SessionState if not SESSION_TRANSITIONS[s]] == [SessionState.CLOSED]


async def test_a_new_session_runs_a_turn_and_persists_it(tmp_path: Path) -> None:
    config = make_config(tmp_path, permissions={"mode": "accept-edits"})
    workspace = make_workspace(tmp_path)
    fakes = fake_wiring(
        response(tool_calls=[call("write", path="hello.py", content='print("hello")\n')]),
        response(tool_calls=[call("bash", command="python hello.py")]),
        response("It prints hello."),
    )
    fakes.sandbox.backend.on("python hello.py", _ok("hello\n"))
    session = build_session(config, workspace=workspace, wiring=fakes.wiring)
    assert state_of(session) is SessionState.NEW

    await session.start()
    assert state_of(session) is SessionState.READY
    events = session.subscribe(name="test", maxsize=10_000)
    result = await session.run("create hello.py and run it")
    session_id = session.session_id
    await session.close()

    assert result.completed
    assert (result.steps, result.text) == (3, "It prints hello.")
    assert state_of(session) is SessionState.CLOSED
    assert fakes.sandbox.text("hello.py") == 'print("hello")\n'
    assert (session.model, session.resumed, session.profile) == (MODEL, False, None)
    # The session file and the trace are under the configured home.
    home = tmp_path / "home"
    assert session.session_path == home / "sessions" / f"{session_id}.jsonl"
    assert session.session_path.is_file()
    traced = trace_events(home, session_id)
    seen = events.drain()
    assert types(traced) == types(seen)
    assert types(traced)[0] == "session.started"
    assert types(traced)[-1] == "session.ended"
    assert [e.seq for e in traced] == list(range(1, len(traced) + 1))
    started = traced[0].event
    assert isinstance(started, SessionStarted)
    assert (started.model, started.workspace, started.resumed) == (MODEL, str(workspace), False)
    # Everything was released, and nothing touched Docker.
    assert fakes.provider.close_calls == 1
    assert fakes.runner.calls == []


async def test_close_is_idempotent_and_a_closed_session_cannot_run(tmp_path: Path) -> None:
    fakes = fake_wiring(response("Hi."))
    session = build_session(
        make_config(tmp_path), workspace=make_workspace(tmp_path), wiring=fakes.wiring
    )
    with pytest.raises(IllegalTransition):
        await session.run("too early")
    with pytest.raises(IllegalTransition):
        _ = session.session_id
    assert session.interrupt() is False

    async with session:
        with pytest.raises(IllegalTransition):
            await session.start()
        await session.run("hello")
    await session.close()

    assert state_of(session) is SessionState.CLOSED
    with pytest.raises(IllegalTransition):
        await session.run("too late")
    assert session.interrupt() is False


async def test_a_session_that_was_never_started_closes_cleanly(tmp_path: Path) -> None:
    session = build_session(
        make_config(tmp_path), workspace=make_workspace(tmp_path), wiring=fake_wiring().wiring
    )
    await session.close()
    assert state_of(session) is SessionState.CLOSED
    assert not (tmp_path / "home").exists()


async def test_an_exception_in_the_block_ends_the_session_with_error(tmp_path: Path) -> None:
    fakes = fake_wiring(response("Hi."))
    session = build_session(
        make_config(tmp_path), workspace=make_workspace(tmp_path), wiring=fakes.wiring
    )

    async def failing_block() -> None:
        async with session:
            await session.run("hello")
            raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        await failing_block()

    ended = trace_events(tmp_path / "home", session.session_id)[-1].event
    assert isinstance(ended, SessionEnded)
    assert (ended.reason, ended.detail) == ("error", "boom")


async def test_missing_workspace_is_a_config_error(tmp_path: Path) -> None:
    session = build_session(
        make_config(tmp_path), workspace=tmp_path / "nowhere", wiring=fake_wiring().wiring
    )
    with pytest.raises(ConfigError, match="workspace directory does not exist"):
        await session.start()
    assert state_of(session) is SessionState.FAILED
    await session.close()
    assert state_of(session) is SessionState.CLOSED


# --- configuration reaches the parts --------------------------------------------------


def test_tools_config_mirrors_tool_limits() -> None:
    assert set(ToolsConfig.model_fields) == {f.name for f in fields(ToolLimits)}
    assert ToolLimits(**ToolsConfig().model_dump()) == ToolLimits()


async def test_tool_limits_come_from_the_configuration(tmp_path: Path) -> None:
    config = make_config(tmp_path, tools={"read_default_lines": 2})
    fakes = fake_wiring(
        response(tool_calls=[call("read", path="notes.txt")]),
        response("Read."),
        files={"notes.txt": "one\ntwo\nthree\nfour\n"},
    )
    async with build_session(
        config, workspace=make_workspace(tmp_path), wiring=fakes.wiring
    ) as session:
        await session.run("read the notes")
        result = next(m for m in session.history if isinstance(m, ToolMessage))

    assert "two" in result.text
    assert "three" not in result.text.split("[")[0]


async def test_engine_limits_come_from_the_configuration(tmp_path: Path) -> None:
    config = make_config(tmp_path, engine={"max_steps": 1})
    fakes = fake_wiring(
        response(tool_calls=[call("bash", command="true")]),
        response("unreachable"),
    )
    async with build_session(
        config, workspace=make_workspace(tmp_path), wiring=fakes.wiring
    ) as session:
        result = await session.run("loop")
        assert (result.reason, result.resumable) == ("step_limit", True)

    ended = trace_events(tmp_path / "home", session.session_id)[-1].event
    assert isinstance(ended, SessionEnded)
    assert ended.reason == "limit"


async def test_tracing_can_be_switched_off(tmp_path: Path) -> None:
    config = make_config(tmp_path, tracing={"enabled": False})
    fakes = fake_wiring(response("Hi."))
    async with build_session(
        config, workspace=make_workspace(tmp_path), wiring=fakes.wiring
    ) as session:
        await session.run("hello")
        assert session.trace_path is None
    assert not (tmp_path / "home" / "traces").exists()
    assert session.session_path.is_file()


# --- notices --------------------------------------------------------------------------


async def test_ignored_settings_and_guardrails_off_become_warnings(tmp_path: Path) -> None:
    config = make_config(tmp_path, guardrails={"mode": "off"})
    ignored = (
        IgnoredSetting(key="sandbox.backend", source="/p/.atrox/config.toml", reason="untrusted"),
    )
    fakes = fake_wiring(response("Hi."))
    session = build_session(
        config, workspace=make_workspace(tmp_path), ignored=ignored, wiring=fakes.wiring
    )
    await session.start()
    # Known at once, published when the first turn starts.
    assert [n.code for n in session.notices] == ["config.ignored_setting", "guardrails.off"]
    events = session.subscribe(maxsize=10_000)
    await session.run("hello")
    await session.close()

    seen = events.drain()
    assert types(seen)[:3] == ["warning", "warning", "session.started"]
    first, second = seen[0].event, seen[1].event
    assert isinstance(first, WarningEvent)
    assert isinstance(second, WarningEvent)
    assert first.code == "config.ignored_setting"
    assert first.details == {
        "key": "sandbox.backend",
        "source": "/p/.atrox/config.toml",
        "reason": "untrusted",
    }
    assert second.code == "guardrails.off"
    assert second.message.startswith("GUARDRAILS OFF")
    assert "sandbox, loop guards and resource caps stay active" in second.message
    # Published once: a second turn does not repeat them.
    assert types(trace_events(tmp_path / "home", session.session_id)).count("warning") == 2


async def test_guardrails_off_ignores_a_contributed_approval_gate(tmp_path: Path) -> None:
    async def policy(parts: SessionParts) -> Contribution:
        return Contribution(approval=DenyBash())

    for mode, denied in (("on", True), ("off", False)):
        home = tmp_path / mode
        home.mkdir()
        config = make_config(home, guardrails={"mode": mode})
        fakes = fake_wiring(response(tool_calls=[call("bash", command="true")]), response("Done."))
        async with build_session(
            config, workspace=make_workspace(home), extensions=[policy], wiring=fakes.wiring
        ) as session:
            await session.run("run true")
        events = trace_events(home / "home", session.session_id)
        assert any(isinstance(e.event, ToolCallDenied) for e in events) is denied


# --- extensions -----------------------------------------------------------------------


async def test_an_extension_adds_tools_and_is_closed_with_the_session(tmp_path: Path) -> None:
    closed: list[str] = []
    seen: list[SessionParts] = []

    async def extension(parts: SessionParts) -> Contribution:
        seen.append(parts)

        async def close() -> None:
            closed.append("extension")

        return Contribution(tools=(EchoTool(),), close=close)

    fakes = fake_wiring(response(tool_calls=[call("echo", value="hi")]), response("Done."))
    async with build_session(
        make_config(tmp_path),
        workspace=make_workspace(tmp_path),
        extensions=[extension],
        wiring=fakes.wiring,
    ) as session:
        await session.run("echo hi")
        results = [m.text for m in session.history if isinstance(m, ToolMessage)]
        assert closed == []

    assert results == ["echo: hi"]
    assert closed == ["extension"]
    # The extension saw the built parts, and its tool was appended after the built-ins.
    assert seen[0].provider is fakes.provider
    assert seen[0].backend is fakes.sandbox.backend
    assert seen[0].session_id == session.session_id
    assert [spec.name for spec in fakes.provider.calls[0].tools][-3:] == ["todo", "explore", "echo"]


async def test_conflicting_extensions_fail_the_start_and_release_everything(
    tmp_path: Path,
) -> None:
    closed: list[str] = []

    async def first(parts: SessionParts) -> Contribution:
        async def close() -> None:
            closed.append("first")

        return Contribution(approval=DenyBash(), close=close)

    async def second(parts: SessionParts) -> Contribution:
        return Contribution(approval=DenyBash())

    fakes = fake_wiring()
    session = build_session(
        make_config(tmp_path),
        workspace=make_workspace(tmp_path),
        extensions=[first, second],
        wiring=fakes.wiring,
    )
    with pytest.raises(ConfigError, match="two extensions provide a approval"):
        await session.start()

    assert state_of(session) is SessionState.FAILED
    assert closed == ["first"]
    assert fakes.provider.close_calls == 1
    # No session file was created, and the trace's lock is free again.
    assert list((tmp_path / "home" / "sessions").glob("*.jsonl")) == []
    await session.close()


# --- resume ---------------------------------------------------------------------------


async def _one_turn(tmp_path: Path, text: str = "First answer.") -> Session:
    fakes = fake_wiring(response(text))
    session = build_session(
        make_config(tmp_path), workspace=make_workspace(tmp_path), wiring=fakes.wiring
    )
    async with session:
        await session.run("first question")
    return session


async def test_resume_continues_history_and_sequence_numbers(tmp_path: Path) -> None:
    first = await _one_turn(tmp_path)
    session_id = first.session_id
    home = tmp_path / "home"
    before = trace_events(home, session_id)

    fakes = fake_wiring(response("Second answer."))
    session = build_session(
        make_config(tmp_path),
        workspace=make_workspace(tmp_path),
        resume=session_id,
        wiring=fakes.wiring,
    )
    async with session:
        assert session.resumed
        assert session.session_id == session_id
        assert [m.role for m in session.history] == ["user", "assistant"]
        await session.run("second question")
        assert [m.role for m in session.history] == ["user", "assistant", "user", "assistant"]

    after = trace_events(home, session_id)
    assert [e.seq for e in after] == list(range(1, len(after) + 1))
    resumed = after[len(before)].event
    assert isinstance(resumed, SessionStarted)
    assert resumed.resumed
    # The model saw the stored conversation, byte for byte, before the new message.
    sent = fakes.provider.calls[0].messages
    assert [m.role for m in sent] == ["system", "user", "assistant", "user"]


async def test_resume_after_a_crash_continues_after_the_traces_last_seq(tmp_path: Path) -> None:
    first = await _one_turn(tmp_path)
    session_id = first.session_id
    home = tmp_path / "home"
    trace = home / "traces" / f"{session_id}.jsonl"
    traced = trace_events(home, session_id)
    last = traced[-1]
    # A crashed run: its events reached the trace, but no turn or end record
    # reached the session file. Then half a line.
    crashed = [last.model_copy(update={"seq": last.seq + n}) for n in (1, 2, 3)]
    with trace.open("ab") as handle:
        for envelope in crashed:
            handle.write(encode(envelope).encode() + b"\n")
        handle.write(b'{"seq": 999999, "torn')

    fakes = fake_wiring(response("After the crash."))
    session = build_session(
        make_config(tmp_path),
        workspace=make_workspace(tmp_path),
        resume=session_id,
        wiring=fakes.wiring,
    )
    async with session:
        events = session.subscribe(maxsize=10_000)
        await session.run("are you there?")
    assert events.drain()[0].seq == last.seq + 4
    seqs = [e.seq for e in trace_events(home, session_id)]
    assert seqs == sorted(set(seqs))


def test_resume_seq_takes_the_higher_of_store_and_trace(tmp_path: Path) -> None:
    trace = tmp_path / "t.jsonl"
    assert resume_seq(7, trace) == 7  # no trace
    trace.write_bytes(b"")
    assert resume_seq(7, trace) == 7  # empty trace
    trace.write_bytes(b'{"seq": 3}\n{"seq": 4}\n')
    assert resume_seq(7, trace) == 7  # the session file is ahead (clean close)
    assert resume_seq(2, trace) == 5  # the trace is ahead (crash)
    trace.write_bytes(b'{"seq": 3}\n{"seq": 4}\n\n{"seq": 5, "tor')
    assert resume_seq(1, trace) == 5  # a torn last line does not count
    trace.write_bytes(b"not json\n")
    assert resume_seq(7, trace) == 7  # unreadable: keep the stored number


async def test_resume_reads_only_the_end_of_a_long_trace(tmp_path: Path) -> None:
    first = await _one_turn(tmp_path)
    home = tmp_path / "home"
    trace = home / "traces" / f"{first.session_id}.jsonl"
    traced = trace_events(home, first.session_id)
    # A last event longer than the part of the file that is read from the end.
    big = traced[-1].model_copy(
        update={
            "seq": traced[-1].seq + 1,
            "event": WarningEvent(code="big", message="x" * 400_000),
        }
    )
    with trace.open("ab") as handle:
        handle.write(encode(big).encode() + b"\n")
    assert resume_seq(1, trace) == traced[-1].seq + 2


async def test_resuming_an_unknown_session_fails_and_releases(tmp_path: Path) -> None:
    fakes = fake_wiring()
    session = build_session(
        make_config(tmp_path),
        workspace=make_workspace(tmp_path),
        resume=SessionId("ses_missing"),
        wiring=fakes.wiring,
    )
    with pytest.raises(SessionError, match="does not exist"):
        await session.start()
    assert state_of(session) is SessionState.FAILED
    assert fakes.provider.close_calls == 1


async def test_a_session_open_elsewhere_cannot_be_resumed(tmp_path: Path) -> None:
    first = await _one_turn(tmp_path)
    config = make_config(tmp_path)
    workspace = make_workspace(tmp_path)
    holder = build_session(
        config, workspace=workspace, resume=first.session_id, wiring=fake_wiring().wiring
    )
    await holder.start()
    try:
        second = build_session(
            config, workspace=workspace, resume=first.session_id, wiring=fake_wiring().wiring
        )
        with pytest.raises(FileLockedError):
            await second.start()
        assert state_of(second) is SessionState.FAILED
    finally:
        await holder.close()
    # Once the holder is gone it works.
    third = build_session(
        config, workspace=workspace, resume=first.session_id, wiring=fake_wiring().wiring
    )
    await third.start()
    await third.close()


async def test_a_locked_trace_fails_the_start_and_frees_the_session(tmp_path: Path) -> None:
    first = await _one_turn(tmp_path)
    config = make_config(tmp_path)
    workspace = make_workspace(tmp_path)
    other = Tracer(tmp_path / "home" / "traces", first.session_id)
    other.open()
    try:
        session = build_session(
            config, workspace=workspace, resume=first.session_id, wiring=fake_wiring().wiring
        )
        with pytest.raises(FileLockedError):
            await session.start()
    finally:
        other.close()
    again = build_session(
        config, workspace=workspace, resume=first.session_id, wiring=fake_wiring().wiring
    )
    await again.start()
    await again.close()


async def test_resume_notes_a_changed_workspace_and_model(tmp_path: Path) -> None:
    first = await _one_turn(tmp_path)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    session = build_session(
        make_config(tmp_path, provider={"model": "another-model"}),
        workspace=elsewhere,
        resume=first.session_id,
        wiring=fake_wiring().wiring,
    )
    await session.start()
    await session.close()
    assert [n.code for n in session.notices] == [
        "session.workspace_changed",
        "session.model_changed",
    ]


# --- turns ----------------------------------------------------------------------------


async def test_interrupt_ends_the_turn_and_the_session_as_interrupted(tmp_path: Path) -> None:
    clock = FakeClock()
    fakes = fake_wiring((Delay(3600.0),), response("Carried on."), clock=clock)
    session = build_session(
        make_config(tmp_path), workspace=make_workspace(tmp_path), wiring=fakes.wiring
    )
    await session.start()
    turn = asyncio.create_task(session.run("think for an hour"))
    await _until(
        lambda: session.agent.state is LoopState.AWAITING_MODEL and len(fakes.provider.calls) == 1
    )

    with pytest.raises(IllegalTransition):
        await session.run("a second turn at the same time")
    assert session.interrupt("test") is True
    result = await turn
    assert (result.reason, result.resumable) == ("interrupted", True)
    assert session.last_result is result

    # The interrupted turn can be carried on in the same session.
    resumed = await session.resume_turn()
    assert resumed.completed
    await session.close()
    ended = trace_events(tmp_path / "home", session.session_id)[-1].event
    assert isinstance(ended, SessionEnded)
    assert ended.reason == "completed"


async def test_close_during_a_turn_interrupts_it_and_keeps_the_session_resumable(
    tmp_path: Path,
) -> None:
    clock = FakeClock()
    fakes = fake_wiring((Delay(3600.0),), clock=clock)
    config = make_config(tmp_path)
    workspace = make_workspace(tmp_path)
    session = build_session(config, workspace=workspace, wiring=fakes.wiring)
    await session.start()
    turn = asyncio.create_task(session.run("think for an hour"))
    await _until(lambda: len(fakes.provider.calls) == 1)

    await session.close()
    result = await turn

    assert result.reason == "interrupted"
    assert state_of(session) is SessionState.CLOSED
    ended = trace_events(tmp_path / "home", session.session_id)[-1].event
    assert isinstance(ended, SessionEnded)
    assert ended.reason == "interrupted"
    again = build_session(
        config,
        workspace=workspace,
        resume=session.session_id,
        wiring=fake_wiring(response("Back.")).wiring,
    )
    async with again:
        assert (await again.resume_turn()).completed


async def test_cancelling_the_caller_leaves_a_resumable_session(tmp_path: Path) -> None:
    clock = FakeClock()
    fakes = fake_wiring((Delay(3600.0),), clock=clock)
    config = make_config(tmp_path)
    workspace = make_workspace(tmp_path)
    session = build_session(config, workspace=workspace, wiring=fakes.wiring)

    async def drive() -> None:
        async with session:
            await session.run("think for an hour")

    task = asyncio.create_task(drive())
    await _until(lambda: len(fakes.provider.calls) == 1)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert state_of(session) is SessionState.CLOSED
    assert fakes.provider.close_calls == 1
    # No TurnResult came back, but the session must not claim it completed: the
    # event and the session file's end record both say interrupted.
    events = trace_events(tmp_path / "home", session.session_id)
    turn_end = next(e.event for e in events if isinstance(e.event, TurnEnded))
    assert turn_end.reason == "interrupted"
    ended = events[-1].event
    assert isinstance(ended, SessionEnded)
    assert ended.reason == "interrupted"
    last_record = json.loads(session.session_path.read_text(encoding="utf-8").splitlines()[-1])
    assert (last_record["record"], last_record["reason"]) == ("end", "interrupted")
    again = build_session(
        config,
        workspace=workspace,
        resume=session.session_id,
        wiring=fake_wiring(response("Back.")).wiring,
    )
    async with again:
        assert [m.role for m in again.history] == ["user"]


async def test_a_turn_after_a_cancelled_one_decides_the_end_reason_again(tmp_path: Path) -> None:
    clock = FakeClock()
    fakes = fake_wiring((Delay(3600.0),), response("Second try."), clock=clock)
    session = build_session(
        make_config(tmp_path), workspace=make_workspace(tmp_path), wiring=fakes.wiring
    )
    await session.start()
    turn = asyncio.create_task(session.run("think for an hour"))
    await _until(lambda: len(fakes.provider.calls) == 1)
    turn.cancel()
    with pytest.raises(asyncio.CancelledError):
        await turn

    assert (await session.run("again, quickly")).completed
    await session.close()

    ended = trace_events(tmp_path / "home", session.session_id)[-1].event
    assert isinstance(ended, SessionEnded)
    assert ended.reason == "completed"


# --- the model server -----------------------------------------------------------------


def _probing(tmp_path: Path, prober: ServerProber, **provider: object) -> Session:
    """A session with a fake sandbox whose provider is built from a probe."""
    fakes = fake_wiring()
    wiring = Wiring(
        backend=fakes.sandbox.backend,
        runner=fakes.runner,
        sink=fakes.sink,
        prober=prober,
    )
    config = make_config(tmp_path, provider={"model": None, **provider})
    return build_session(config, workspace=make_workspace(tmp_path), env={}, wiring=wiring)


async def test_unreachable_lm_studio_says_how_to_start_it(tmp_path: Path) -> None:
    session = _probing(tmp_path, fixed_prober(reachable=False, detail="ConnectError: refused"))
    with pytest.raises(ProviderUnavailable) as excinfo:
        await session.start()
    message = str(excinfo.value)
    assert "LM Studio server not running on :1234" in message
    assert "`lms server start`" in message
    assert "ConnectError: refused" in message
    assert state_of(session) is SessionState.FAILED
    assert not (tmp_path / "home").exists()


async def test_a_server_without_a_chat_model_is_an_error(tmp_path: Path) -> None:
    session = _probing(tmp_path, fixed_prober(ModelInfo(id="text-embedding-nomic")))
    with pytest.raises(ProviderUnavailable, match="lists no chat model"):
        await session.start()


async def test_the_loaded_model_is_selected_and_picks_the_profile(tmp_path: Path) -> None:
    statuses: list[str] = []
    session = _probing(
        tmp_path,
        fixed_prober(
            ModelInfo(id="text-embedding-nomic", kind="embeddings", loaded=False),
            ModelInfo(id="some-llama", kind="llm", loaded=False),
            ModelInfo(id="qwen3.8-27b", kind="llm", loaded=True, context_length=32_768),
        ),
    )
    await session.start(statuses.append)
    try:
        assert session.model == "qwen3.8-27b"
        assert session.profile is QWEN3
        # The configured window (49152) does not fit the loaded context.
        assert session.context.window_tokens == 32_768
        # The summary size comes from the profile when the configuration has none.
        assert session.context.summary_max_tokens == QWEN3.summary_max_tokens == 3_000
        assert [n.code for n in session.notices] == ["context.window_lowered"]
        assert statuses == ["checking the model server at http://localhost:1234/v1"]
    finally:
        await session.close()


async def test_model_notices(tmp_path: Path) -> None:
    session = _probing(
        tmp_path,
        fixed_prober(ModelInfo(id="qwen3-a", kind="llm", loaded=False, context_length=None)),
        model="qwen3-a",
    )
    await session.start()
    await session.close()
    assert [n.code for n in session.notices] == ["provider.model_not_loaded"]

    other = tmp_path / "other"
    other.mkdir()
    session = _probing(other, fixed_prober(ModelInfo(id="qwen3-a")), model="qwen3-b")
    await session.start()
    await session.close()
    assert session.model == "qwen3-b"
    assert [n.code for n in session.notices] == ["provider.model_not_listed"]


async def test_a_context_smaller_than_the_reserve_is_a_config_error(tmp_path: Path) -> None:
    session = _probing(
        tmp_path, fixed_prober(ModelInfo(id="tiny", kind="llm", loaded=True, context_length=4096))
    )
    with pytest.raises(ConfigError, match="context of 4096 tokens"):
        await session.start()


async def test_a_refused_key_is_reported(tmp_path: Path) -> None:
    async def prober(config: ProviderConfig) -> ServerProbe:
        return ServerProbe(
            url="u", reachable=False, status=401, detail="HTTP 401", unauthorized=True
        )

    session = _probing(tmp_path, prober)
    with pytest.raises(ProviderError, match="refused the request"):
        await session.start()


# --- the sandbox ----------------------------------------------------------------------


def _docker_session(tmp_path: Path, docker: FakeDocker, **sandbox: object) -> Session:
    fakes = fake_wiring(response("Hi."))
    wiring = Wiring(provider=fakes.provider, runner=ScriptedProcessRunner(docker), sink=fakes.sink)
    config = make_config(tmp_path, sandbox=dict(sandbox))
    return build_session(config, workspace=make_workspace(tmp_path), wiring=wiring)


async def test_missing_docker_is_explained(tmp_path: Path) -> None:
    session = _docker_session(tmp_path, FakeDocker(installed=False))
    with pytest.raises(SandboxError) as excinfo:
        await session.start()
    message = str(excinfo.value)
    assert "Docker is not installed or not on PATH" in message
    assert "--sandbox host" in message
    # Nothing was created for a session that could not start.
    assert not (tmp_path / "home").exists()


async def test_a_stopped_docker_daemon_is_explained(tmp_path: Path) -> None:
    session = _docker_session(tmp_path, FakeDocker(daemon=False))
    with pytest.raises(SandboxError, match="daemon is not running") as excinfo:
        await session.start()
    assert "Cannot connect to the Docker daemon" in str(excinfo.value)


async def test_a_missing_compose_plugin_is_explained(tmp_path: Path) -> None:
    session = _docker_session(tmp_path, FakeDocker(compose=False))
    with pytest.raises(SandboxError, match="`docker compose` plugin is missing"):
        await session.start()


async def test_the_sandbox_container_is_started_for_the_workspace(tmp_path: Path) -> None:
    docker = FakeDocker(image=False)
    statuses: list[str] = []
    session = _docker_session(tmp_path, docker)
    await session.start(statuses.append)
    try:
        assert isinstance(session.backend, DockerBackend)
        assert docker.container is not None
        assert docker.container["workspace"] == make_workspace(tmp_path).as_posix()
        assert docker.container["image"] == "atrox-sandbox:latest"
        assert statuses[-1].startswith("building the sandbox image atrox-sandbox:latest")
        await session.run("hello")
    finally:
        await session.close()
    # The container's state changes are events of the session.
    changes = [
        e.event
        for e in trace_events(tmp_path / "home", session.session_id)
        if isinstance(e.event, StateChanged) and e.event.machine == "sandbox"
    ]
    assert [(c.old, c.new) for c in changes] == [("absent", "creating"), ("creating", "running")]
    # The session does not stop the container: it belongs to the workspace.
    assert not any("stop" in argv or "down" in argv for argv in docker.commands)


async def test_a_failing_compose_up_says_what_to_try(tmp_path: Path) -> None:
    session = _docker_session(tmp_path, FakeDocker(up_fails=True))
    with pytest.raises(SandboxError) as excinfo:
        await session.start()
    message = str(excinfo.value)
    assert "pull access denied" in message
    assert "atrox sandbox up --build" in message
    assert state_of(session) is SessionState.FAILED


async def test_the_host_backend_is_built_without_docker_and_warned_about(tmp_path: Path) -> None:
    docker = FakeDocker(installed=False)
    session = _docker_session(tmp_path, docker, backend="host")
    await session.start()
    try:
        assert isinstance(session.backend, HostBackend)
        assert session.backend.host_workspace == make_workspace(tmp_path).resolve()
        assert [n.code for n in session.notices] == ["sandbox.host"]
        assert docker.commands == []
    finally:
        await session.close()


async def test_guardrails_off_on_the_host_says_so(tmp_path: Path) -> None:
    fakes = fake_wiring()
    wiring = Wiring(provider=fakes.provider, runner=fakes.runner, sink=fakes.sink)
    config = make_config(tmp_path, sandbox={"backend": "host"}, guardrails={"mode": "off"})
    session = build_session(config, workspace=make_workspace(tmp_path), wiring=wiring)
    await session.start()
    await session.close()
    assert "The sandbox is off too" in session.notices[0].message


# --- helpers --------------------------------------------------------------------------


def _ok(stdout: str) -> ExecResult:
    return fake_result(stdout=stdout)


async def _until(predicate: Callable[[], bool], *, tries: int = 2000) -> None:
    # Real (if short) sleeps: a session start hands work to threads (the search for
    # project instructions), which a loop of zero sleeps can outrun on a slow runner.
    for _ in range(tries):
        if predicate():
            return
        await asyncio.sleep(0.005)
    raise AssertionError("condition not reached")


def test_the_configured_summary_size_wins_over_the_profile() -> None:
    configured = ContextConfig(summary_max_tokens=1_200)

    assert _profile_context(configured, QWEN3).summary_max_tokens == 1_200
    assert _profile_context(ContextConfig(), QWEN3).summary_max_tokens == 3_000
    # No profile, or one without a size: left to the context layer (derived).
    assert _profile_context(ContextConfig(), None).summary_max_tokens is None
    assert _profile_context(ContextConfig(), GENERIC).summary_max_tokens is None

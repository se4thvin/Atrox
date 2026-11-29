"""Smaller behaviours fixed after review: constrained answers, gate failures, failed writes."""

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest
from engine_fixtures import CREATED_AT, MODEL, SESSION, make_rig, wait_until

from atrox.core import EngineConfig, ProviderError, SessionError, UserMessage
from atrox.engine import (
    NOTE_PREFIX,
    ApprovalRequest,
    ApprovalVerdict,
    LoopState,
    SessionHeader,
    SessionStore,
    TurnEndReason,
    build_prefix,
)
from atrox.engine.sessions import SessionLog
from atrox.events import ApprovalResolved, ToolCallDenied, WarningEvent
from atrox.providers.fake import Fail, RawToolCall, response
from atrox.tools import default_registry

BAD = RawToolCall("read", "{}")


def call(name: str, **arguments: Any) -> RawToolCall:
    return RawToolCall(name, json.dumps(arguments))


# --- constrained retry -----------------------------------------------------------------


async def test_a_constrained_answer_that_is_not_a_call_is_not_taken_as_the_final_answer() -> None:
    rig = make_rig(
        [
            response(tool_calls=[BAD]),
            response(tool_calls=[BAD]),
            response('{"name": "read", "arguments": {"path": 3}}'),  # constrained; no call
            response(tool_calls=[call("read", path="a.txt")]),
            response("Done."),
        ],
        files={"a.txt": "x\n"},
    )

    result = await rig.agent.run_turn("read it")

    assert (result.completed, result.text) == (True, "Done.")
    assert rig.provider.calls[2].settings.response_format is not None
    notes = [
        m.text
        for m in rig.agent.history
        if isinstance(m, UserMessage) and m.text.startswith(NOTE_PREFIX)
    ]
    assert len(notes) == 1
    assert "had to be a single tool call" in notes[0]
    # The JSON text never became an assistant message.
    assert not any(m.role == "assistant" and '"name"' in m.text for m in rig.agent.history)


@pytest.mark.parametrize(
    ("status", "refused"), [(400, True), (422, True), (None, True), (401, False), (500, False)]
)
async def test_only_a_bad_request_switches_the_constrained_retry_off(
    status: int | None, refused: bool
) -> None:
    rig = make_rig(
        [
            response(tool_calls=[BAD]),
            response(tool_calls=[BAD]),
            [Fail(ProviderError("request failed", status_code=status))],
            response("Giving up."),
        ]
    )

    result = await rig.agent.run_turn("go")

    codes = [e.code for e in rig.of(WarningEvent)]
    if refused:
        assert result.completed
        assert "engine.constrained_unsupported" in codes
    else:
        # Credentials or a server fault: an ordinary error, the capability is kept.
        assert (result.reason, result.state) == ("error", LoopState.FAILED)
        assert "engine.constrained_unsupported" not in codes


def test_turn_end_reasons_are_a_closed_set() -> None:
    reasons: tuple[TurnEndReason, ...] = (
        "completed",
        "interrupted",
        "step_limit",
        "token_limit",
        "time_limit",
        "provider_unavailable",
        "loop_guard",
        "no_progress",
        "context_overflow",
        "error",
    )
    assert len(set(reasons)) == 10


# --- approval gate ---------------------------------------------------------------------


class SlowGate:
    """``check`` never answers; ``wait`` raises."""

    def __init__(self, *, hang_check: bool) -> None:
        self.hang_check = hang_check
        self.checking = asyncio.Event()

    async def check(self, request: ApprovalRequest) -> ApprovalVerdict:
        self.checking.set()
        if self.hang_check:
            await asyncio.Event().wait()
        return ApprovalVerdict.ask()

    async def wait(self, request: ApprovalRequest, approval_id: str) -> ApprovalVerdict:
        raise RuntimeError("prompt crashed")


async def test_a_gate_check_that_never_answers_times_out_as_a_denial() -> None:
    gate = SlowGate(hang_check=True)
    rig = make_rig(
        [response(tool_calls=[call("bash", command="x")]), response("Not run.")],
        approval=gate,
        config=EngineConfig(approval_timeout_s=30),
    )

    task = asyncio.create_task(rig.agent.run_turn("go"))
    await wait_until(gate.checking.is_set)
    await rig.clock.run_for(30)
    result = await task

    assert result.completed
    denied = rig.of(ToolCallDenied)[0]
    assert denied.by == "timeout"
    assert "did not answer within 30 s" in denied.reason
    assert rig.sandbox.backend.calls == []


async def test_a_gate_that_breaks_while_asking_still_resolves_the_approval() -> None:
    rig = make_rig(
        [response(tool_calls=[call("bash", command="x")])], approval=SlowGate(hang_check=False)
    )

    result = await rig.agent.run_turn("go")

    assert (result.reason, result.state) == ("error", LoopState.FAILED)
    resolved = rig.of(ApprovalResolved)[0]
    assert (resolved.decision, resolved.by) == ("denied", "error")
    assert resolved.reason == "RuntimeError: prompt crashed"
    assert rig.tool_messages()[0].is_error


# --- session log -----------------------------------------------------------------------


class FailingHandle:
    """Wraps a file: the next ``write`` puts half the data on disk and fails."""

    def __init__(self, handle: Any) -> None:
        self._handle = handle
        self.fail_next = False

    def write(self, data: bytes) -> int:
        if self.fail_next:
            self.fail_next = False
            self._handle.write(data[: len(data) // 2])
            self._handle.flush()
            raise OSError(28, "No space left on device")
        return int(self._handle.write(data))

    def __getattr__(self, name: str) -> Any:
        return getattr(self._handle, name)


def test_a_failed_append_leaves_the_file_loadable(tmp_path: Path) -> None:
    store = SessionStore(tmp_path)
    header = SessionHeader(
        session_id=SESSION,
        created_at=CREATED_AT,
        model=MODEL,
        prefix=build_prefix(default_registry().specs()),
    )
    log = store.create(header)
    log.append_message(UserMessage.from_text("one"))
    wrapped = FailingHandle(log._handle)
    log._handle = wrapped  # type: ignore[assignment]
    wrapped.fail_next = True

    with pytest.raises(OSError, match="No space left"):
        log.append_message(UserMessage.from_text("two " * 50))

    assert log.message_count == 1  # the failed message was not counted
    assert store.load(SESSION).messages == (UserMessage.from_text("one"),)
    assert not store.load(SESSION).torn  # the half line was cut off again
    # Later appends land on a line of their own.
    assert log.append_message(UserMessage.from_text("three")) == 1
    log.close()
    assert [m.text for m in store.load(SESSION).messages] == ["one", "three"]
    assert isinstance(log, SessionLog)


def test_an_unknown_record_kind_is_refused_not_skipped(tmp_path: Path) -> None:
    store = SessionStore(tmp_path)
    header = SessionHeader(
        session_id=SESSION,
        created_at=CREATED_AT,
        model=MODEL,
        prefix=build_prefix(default_registry().specs()),
    )
    log = store.create(header)
    log.append_message(UserMessage.from_text("one"))
    log.close()
    path = store.path(SESSION)
    path.write_bytes(path.read_bytes() + b'{"record":"rewind","to":0}\n\n')

    with pytest.raises(SessionError, match=r":3: unknown record kind 'rewind'"):
        store.load(SESSION)

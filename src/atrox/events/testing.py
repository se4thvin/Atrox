"""Test helpers for code built on ``atrox.events``.

Importable from tests of any layer above ``events``.
"""

from datetime import UTC, datetime, timedelta
from typing import Final

from atrox.core import (
    GoalId,
    ReasoningPart,
    SessionId,
    TextPart,
    ToolCallId,
    ToolCallPart,
    TurnId,
    Usage,
)
from atrox.events.types import (
    ApprovalRequested,
    ApprovalResolved,
    CompactionCompleted,
    CompactionFailed,
    CompactionProgress,
    CompactionStarted,
    ContextBudgetUpdated,
    ContextMaskApplied,
    Envelope,
    ErrorEvent,
    Event,
    GoalEnded,
    GoalProgress,
    GoalStarted,
    GoalVerified,
    HookBlocked,
    HookCompleted,
    HookStarted,
    InterruptRequested,
    LoopGuardTriggered,
    MemoryWritten,
    ModelReasoningDelta,
    ModelRequestStarted,
    ModelResponseComplete,
    ModelResponseDiscarded,
    ModelTextDelta,
    ModelTimings,
    ModelToolCallComplete,
    ModelToolCallDelta,
    PolicyModeChanged,
    SessionEnded,
    SessionStarted,
    SessionTainted,
    StateChanged,
    SteeringDelivered,
    SteeringQueued,
    SubagentEnded,
    SubagentEvent,
    SubagentStarted,
    ToolCallApproved,
    ToolCallAwaitingApproval,
    ToolCallCompleted,
    ToolCallDenied,
    ToolCallRequested,
    ToolCallStarted,
    ToolOutputChunk,
    TraceTruncated,
    TurnEnded,
    TurnStarted,
    WarningEvent,
)

__all__ = ["SAMPLE_SESSION_ID", "sample_envelopes", "sample_events"]

SAMPLE_SESSION_ID: Final[SessionId] = SessionId("ses_01JDV5Q8K0000000000000000A")
_TURN: Final[TurnId] = TurnId("turn_01JDV5Q8K0000000000000000B")
_CALL: Final[ToolCallId] = ToolCallId("call_01JDV5Q8K0000000000000000C")
_GOAL: Final[GoalId] = GoalId("goal_01JDV5Q8K0000000000000000D")
_EXPLORE_CALL: Final[ToolCallId] = ToolCallId("call_01JDV5Q8K0000000000000000E")
_CHILD: Final[SessionId] = SessionId("ses_01JDV5Q8K0000000000000000F")
_START: Final[datetime] = datetime(2026, 11, 28, 12, 0, 0, tzinfo=UTC)
_STEP: Final[timedelta] = timedelta(milliseconds=250)


def sample_events() -> tuple[Event, ...]:
    """Return one realistic event of every known type, in a plausible order.

    The examples in ``docs/PROTOCOL.md`` are these events; codec and rendering tests
    use them to cover every type.
    """
    call = ToolCallPart(
        id=_CALL,
        name="bash",
        arguments='{"command":"pytest -q"}',
        parsed={"command": "pytest -q"},
    )
    return (
        SessionStarted(model="qwen3.8-27b", profile="qwen3", workspace="/workspace"),
        GoalStarted(goal_id=_GOAL, objective="Make the test suite pass", status="active"),
        TurnStarted(turn_id=_TURN),
        StateChanged(machine="agent_loop", old="idle", new="awaiting_model", reason="user message"),
        ContextBudgetUpdated(
            window_tokens=49152,
            prefix_tokens=4800,
            history_tokens=1200,
            history_budget_tokens=33000,
        ),
        ModelRequestStarted(
            turn_id=_TURN, step=1, model="qwen3.8-27b", message_count=3, tool_count=9
        ),
        ModelReasoningDelta(turn_id=_TURN, step=1, text="Run the tests first."),
        ModelTextDelta(turn_id=_TURN, step=1, text="Running the tests."),
        ModelToolCallDelta(
            turn_id=_TURN,
            step=1,
            index=0,
            tool_call_id=_CALL,
            name="bash",
            arguments_delta='{"command":',
        ),
        ModelToolCallComplete(turn_id=_TURN, step=1, index=0, call=call),
        ModelResponseComplete(
            turn_id=_TURN,
            step=1,
            finish_reason="tool_calls",
            content=(
                ReasoningPart(text="Run the tests first."),
                TextPart(text="Running the tests."),
                call,
            ),
            usage=Usage(
                input_tokens=6000, output_tokens=40, cached_input_tokens=4800, reasoning_tokens=6
            ),
            timings=ModelTimings(
                total_ms=2150, first_token_ms=950, server_prompt_ms=900, server_generation_ms=1200
            ),
        ),
        ToolCallRequested(
            turn_id=_TURN, tool_call_id=_CALL, name="bash", arguments={"command": "pytest -q"}
        ),
        ToolCallAwaitingApproval(turn_id=_TURN, tool_call_id=_CALL, approval_id="apr_1"),
        ApprovalRequested(
            approval_id="apr_1",
            kind="tool_call",
            summary="bash: pytest -q",
            payload={"command": "pytest -q"},
            tool_call_id=_CALL,
        ),
        ApprovalResolved(approval_id="apr_1", decision="approved", by="user"),
        ToolCallApproved(turn_id=_TURN, tool_call_id=_CALL, by="user"),
        ToolCallDenied(
            turn_id=_TURN,
            tool_call_id=_CALL,
            by="policy",
            rule="deny.git_push",
            reason="pushing needs approval",
        ),
        ToolCallStarted(turn_id=_TURN, tool_call_id=_CALL, name="bash"),
        ToolOutputChunk(turn_id=_TURN, tool_call_id=_CALL, stream="stdout", text="12 passed\n"),
        ToolCallCompleted(
            turn_id=_TURN,
            tool_call_id=_CALL,
            name="bash",
            is_error=False,
            content="12 passed\n",
            capped=False,
            raw_output_path=".agent/logs/out/call_01JDV5Q8K0000000000000000C.log",
            exit_code=0,
            duration_ms=830,
        ),
        LoopGuardTriggered(turn_id=_TURN, kind="identical_call", count=3, action="nudge"),
        SteeringQueued(mode="inject", text="Use pytest -x.", pending=1),
        SteeringDelivered(mode="inject", turn_id=_TURN, text="Use pytest -x."),
        InterruptRequested(turn_id=_TURN, during="tools", reason="user pressed Esc"),
        ContextMaskApplied(masked_results=14, tokens_before=21000, tokens_after=12500),
        CompactionStarted(trigger="threshold", tokens_before=27000),
        CompactionCompleted(
            tokens_before=27000, tokens_after=16000, summary_tokens=1400, duration_ms=41000
        ),
        CompactionFailed(reason="summary request timed out", consecutive_failures=1),
        MemoryWritten(path=".agent/progress.md", kind="progress", bytes_written=512),
        GoalProgress(
            goal_id=_GOAL,
            status="verifying",
            detail="session 2 claims completion",
            previous="working",
            sessions=2,
            tokens=48210,
        ),
        WarningEvent(
            code="provider.retry",
            message="model server returned 503, retrying",
            details={"attempt": 2},
        ),
        ErrorEvent(
            code="provider.unavailable",
            message="model server is not reachable",
            error_type="ProviderUnavailable",
            fatal=True,
        ),
        TurnEnded(turn_id=_TURN, reason="completed", steps=1),
        GoalEnded(goal_id=_GOAL, outcome="completed"),
        SessionEnded(reason="completed"),
        TraceTruncated(limit_bytes=268435456),
        CompactionProgress(phase="summarising", summary_tokens=600),
        # New samples go at the end, so the documented examples before them keep
        # their `seq` and `ts`.
        PolicyModeChanged(mode="default", guardrails="on", by="config"),
        HookStarted(
            hook_event="PreToolUse",
            hook_id="user:PreToolUse[0][0]",
            command="python3 ~/.atrox/hooks/no_push.py",
            tool_call_id=_CALL,
        ),
        HookCompleted(
            hook_event="PreToolUse",
            hook_id="user:PreToolUse[0][0]",
            status="blocking",
            exit_code=2,
            duration_ms=140,
            message="pushing is not allowed from this machine",
            tool_call_id=_CALL,
        ),
        HookBlocked(
            hook_event="PreToolUse",
            decision="deny",
            reason="pushing is not allowed from this machine",
            hook_ids=("user:PreToolUse[0][0]",),
            tool_call_id=_CALL,
        ),
        SessionTainted(
            source_kind="mcp",
            source="mcp__github__get_issue",
            detail="output of the MCP server 'github', which is not marked trusted",
            tool_call_id=_CALL,
        ),
        SubagentStarted(
            tool_call_id=_EXPLORE_CALL,
            child_session_id=_CHILD,
            agent="explore",
            task="Where is the retry delay configured?",
        ),
        SubagentEvent(
            tool_call_id=_EXPLORE_CALL,
            child_session_id=_CHILD,
            envelope={
                "arguments": {"pattern": "retry"},
                "name": "grep",
                "protocol_version": 1,
                "routed_name": None,
                "seq": 4,
                "session_id": _CHILD,
                "tool_call_id": "call_1",
                "ts": "2026-11-28T12:00:10.400000Z",
                "turn_id": "turn_01JDV5Q8K0000000000000000G",
                "type": "tool.requested",
            },
        ),
        SubagentEnded(
            tool_call_id=_EXPLORE_CALL,
            child_session_id=_CHILD,
            agent="explore",
            reason="completed",
            steps=4,
            tool_calls=5,
            input_tokens=21000,
            output_tokens=900,
            report_tokens=310,
            duration_ms=64000,
        ),
        GoalVerified(
            goal_id=_GOAL,
            passed=False,
            exit_code=1,
            duration_ms=8200,
            output="FAILED tests/test_calc.py::test_add - assert -1 == 5",
            sha256="9f2c1e0b7d3a4c5e6f708192a3b4c5d6e7f8091a2b3c4d5e6f708192a3b4c5d6",
        ),
        ModelResponseDiscarded(
            turn_id=_TURN, step=2, reason="reasoning_budget", kind="seconds", retry_effort="off"
        ),
    )


def sample_envelopes() -> tuple[Envelope, ...]:
    """Return :func:`sample_events` in envelopes: ``seq`` from 1, ``ts`` 250 ms apart."""
    return tuple(
        Envelope(
            session_id=SAMPLE_SESSION_ID,
            seq=index + 1,
            ts=_START + index * _STEP,
            event=event,
        )
        for index, event in enumerate(sample_events())
    )

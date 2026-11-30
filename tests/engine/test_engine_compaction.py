"""The compaction hook: when the loop calls a ``Compactor`` and what it does with the answer."""

import asyncio
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from engine_fixtures import (
    CREATED_AT,
    MODEL,
    SESSION,
    Rig,
    assert_valid_history,
    make_rig,
    wait_until,
)

from atrox.core import (
    AssistantMessage,
    ContextLengthExceeded,
    EngineConfig,
    Message,
    TextPart,
    ToolCallId,
    ToolCallPart,
    UserMessage,
)
from atrox.engine import (
    AgentDeps,
    CompactionRequest,
    CompactionResult,
    History,
    LoopState,
    SessionHeader,
    SessionStore,
    build_prefix,
)
from atrox.engine.loop import Agent
from atrox.events import (
    CompactionCompleted,
    CompactionFailed,
    CompactionStarted,
    ErrorEvent,
    StateChanged,
    WarningEvent,
)
from atrox.providers.fake import Fail, RawToolCall, ScriptStep, response
from atrox.tools import default_registry

SUMMARY: tuple[Message, ...] = (
    UserMessage.from_text("task: fix the tests"),
    AssistantMessage(content=(TextPart(text="Summary: two tests fixed, one left."),)),
    UserMessage.from_text("continue"),
)


def call(name: str, **arguments: Any) -> RawToolCall:
    return RawToolCall(name, json.dumps(arguments))


class ScriptedCompactor:
    """Is due above a token threshold; answers with scripted results."""

    def __init__(
        self,
        results: Sequence[CompactionResult | Exception | None],
        *,
        due_above: int | None = None,
        due_from_call: int | None = None,
    ) -> None:
        self.results = list(results)
        self.due_above = due_above
        self.due_from_call = due_from_call
        self.requests: list[CompactionRequest] = []
        self.due_calls: list[tuple[int, int]] = []
        self.started = asyncio.Event()
        self.release: asyncio.Event | None = None
        self.refusal: str | None = None
        self.prechecks = 0

    def precheck(self, history: tuple[Message, ...], history_budget_tokens: int) -> str | None:
        self.prechecks += 1
        return self.refusal

    def due(self, history_tokens: int, history_budget_tokens: int) -> bool:
        self.due_calls.append((history_tokens, history_budget_tokens))
        if self.due_from_call is not None:
            return len(self.due_calls) >= self.due_from_call
        return self.due_above is not None and history_tokens > self.due_above

    async def compact(self, request: CompactionRequest) -> CompactionResult | None:
        self.requests.append(request)
        self.started.set()
        if self.release is not None:
            await self.release.wait()
        result = self.results.pop(0)
        if isinstance(result, Exception):
            raise result
        return result


def rig_with(
    compactor: ScriptedCompactor,
    scripts: Sequence[Sequence[ScriptStep]],
    **kwargs: Any,
) -> Rig:
    """Build a rig whose agent has ``compactor`` (the fixture's deps are frozen)."""
    rig = make_rig(scripts, **kwargs)
    deps = AgentDeps(
        provider=rig.deps.provider,
        registry=rig.deps.registry,
        tool_context=rig.deps.tool_context,
        pipeline=rig.deps.pipeline,
        bus=rig.deps.bus,
        clock=rig.deps.clock,
        ids=rig.deps.ids,
        config=rig.deps.config,
        context=rig.deps.context,
        profile=rig.deps.profile,
        compactor=compactor,
    )
    rig.agent = Agent(deps, rig.header, history=kwargs.get("history", ()), log=kwargs.get("log"))
    return rig


def loop_states(rig: Rig) -> list[str]:
    return [e.new for e in rig.of(StateChanged) if e.machine == "agent_loop"]


OVERFLOW = [Fail(ContextLengthExceeded("prompt too long", status_code=400))]


async def test_an_overflow_is_compacted_and_the_request_made_again() -> None:
    compactor = ScriptedCompactor([CompactionResult(SUMMARY, summary_tokens=12)])
    rig = rig_with(compactor, [OVERFLOW, response("Carrying on.")])

    result = await rig.agent.run_turn("continue")

    assert (result.completed, result.steps, result.text) == (True, 2, "Carrying on.")
    (request,) = compactor.requests
    assert request.trigger == "context_exceeded"
    assert request.history == (UserMessage.from_text("continue"),)
    assert request.prefix is rig.agent.prefix
    assert request.history_tokens > 0
    assert request.history_budget_tokens > 0
    # The history was replaced; the retry sent prefix + compacted history.
    assert rig.agent.history[:3] == SUMMARY
    assert rig.requests()[1] == (rig.agent.prefix.system, *SUMMARY)
    assert loop_states(rig) == ["awaiting_model", "compacting", "awaiting_model", "done"]
    started, completed = rig.of(CompactionStarted)[0], rig.of(CompactionCompleted)[0]
    assert started.trigger == "context_exceeded"
    assert started.tokens_before == request.history_tokens
    assert completed.tokens_before == started.tokens_before
    assert (completed.summary_tokens, completed.tokens_after > 0) == (12, True)
    assert rig.of(ErrorEvent)[0].code == "context.length_exceeded"


async def test_the_compactor_is_asked_at_the_safe_point_before_each_request() -> None:
    # Not due before the first request, due before the second one.
    compactor = ScriptedCompactor([CompactionResult(SUMMARY)], due_from_call=2)
    rig = rig_with(
        compactor, [response(tool_calls=[call("bash", command="ls")]), response("Done.")]
    )

    result = await rig.agent.run_turn("go")

    assert result.completed
    assert len(compactor.due_calls) == 2
    (request,) = compactor.requests
    assert request.trigger == "threshold"
    # Asked between steps: the history it got is valid (calls answered).
    assert_valid_history(request.history)
    assert [m.role for m in request.history] == ["user", "assistant", "tool"]
    assert rig.requests()[1] == (rig.agent.prefix.system, *SUMMARY)
    assert loop_states(rig) == [
        "awaiting_model",
        "running_tools",
        "awaiting_model",
        "compacting",
        "awaiting_model",
        "done",
    ]
    assert compactor.due_calls[0][1] == request.history_budget_tokens


async def test_a_compaction_asked_for_runs_once_at_the_next_safe_point_as_manual() -> None:
    compactor = ScriptedCompactor([CompactionResult(SUMMARY)])
    rig = rig_with(compactor, [response("One."), response("Two.")])
    await rig.agent.run_turn("first")
    assert compactor.requests == []

    assert rig.agent.request_compaction()
    assert rig.agent.request_compaction()
    result = await rig.agent.run_turn("second")

    assert result.completed
    (request,) = compactor.requests
    assert request.trigger == "manual"
    assert [e.trigger for e in rig.of(CompactionStarted)] == ["manual"]
    assert compactor.prechecks == 1


async def test_a_compaction_that_cannot_help_is_not_run_and_says_why() -> None:
    # Issue #118: no handoff, no summary, no failure: a warning that says why.
    compactor = ScriptedCompactor([])
    compactor.refusal = "there is nothing to compact yet: the history is about 900 tokens"
    rig = rig_with(compactor, [response("One."), response("Two.")])
    await rig.agent.run_turn("first")
    assert rig.agent.compaction_refusal() == compactor.refusal

    rig.agent.request_compaction()
    result = await rig.agent.run_turn("second")

    assert result.completed
    assert compactor.requests == []
    assert rig.of(CompactionStarted) == []
    assert rig.of(CompactionFailed) == []
    (warning,) = [w for w in rig.of(WarningEvent) if w.code == "context.nothing_to_compact"]
    assert warning.message.endswith(compactor.refusal)
    assert "compacting" not in loop_states(rig)
    assert len(rig.provider.calls) == 2


def test_without_a_compactor_a_compaction_cannot_be_asked_for() -> None:
    rig = make_rig([])
    assert not rig.agent.request_compaction()
    assert rig.agent.compaction_refusal() is None


async def test_a_failed_threshold_compaction_does_not_stop_the_turn() -> None:
    compactor = ScriptedCompactor([RuntimeError("summary request timed out"), None], due_above=0)
    step = response(tool_calls=[call("bash", command="true")])
    rig = rig_with(compactor, [step, step, step, response("Done.")])

    result = await rig.agent.run_turn("go")

    assert result.completed
    failed = rig.of(CompactionFailed)
    assert [(e.reason, e.consecutive_failures) for e in failed] == [
        ("RuntimeError: summary request timed out", 1),
        ("the compactor returned no history", 2),
    ]
    # After two failures in a row the loop stops asking for the rest of the turn.
    assert len(compactor.requests) == 2
    assert len(rig.provider.calls) == 4
    assert rig.of(CompactionCompleted) == []
    assert [m.role for m in rig.agent.history][:2] == ["user", "assistant"]  # untouched


async def test_an_overflow_that_cannot_be_compacted_ends_the_turn() -> None:
    compactor = ScriptedCompactor([None])
    rig = rig_with(compactor, [OVERFLOW])

    result = await rig.agent.run_turn("go")

    assert (result.reason, result.state) == ("context_overflow", LoopState.FAILED)
    assert result.detail is not None
    assert result.detail.endswith("and could not be compacted")
    assert rig.of(CompactionFailed)[0].consecutive_failures == 1
    assert loop_states(rig) == ["awaiting_model", "compacting", "awaiting_model", "failed"]


async def test_a_compacted_history_with_open_tool_calls_is_refused() -> None:
    broken = (
        UserMessage.from_text("task"),
        AssistantMessage(
            content=(ToolCallPart(id=ToolCallId("c"), name="bash", arguments="{}", parsed={}),)
        ),
    )
    compactor = ScriptedCompactor([CompactionResult(broken)])
    rig = rig_with(compactor, [OVERFLOW])

    result = await rig.agent.run_turn("go")

    assert result.reason == "context_overflow"
    assert rig.of(CompactionFailed)[0].reason == "the compacted history has unanswered tool calls"
    assert rig.agent.history == (UserMessage.from_text("go"),)


async def test_compaction_can_be_interrupted_and_leaves_the_history_alone() -> None:
    compactor = ScriptedCompactor([CompactionResult(SUMMARY)])
    compactor.release = asyncio.Event()
    rig = rig_with(compactor, [OVERFLOW])

    task = asyncio.create_task(rig.agent.run_turn("go"))
    await wait_until(compactor.started.is_set)
    assert rig.agent.state is LoopState.COMPACTING
    assert rig.agent.interrupt()
    result = await task

    assert (result.reason, result.state) == ("interrupted", LoopState.INTERRUPTED)
    assert result.detail == "interrupted during compaction"
    assert rig.agent.history == (UserMessage.from_text("go"),)
    assert loop_states(rig)[-2:] == ["compacting", "interrupted"]


async def test_compaction_respects_the_turn_time_cap() -> None:
    compactor = ScriptedCompactor([CompactionResult(SUMMARY)])
    compactor.release = asyncio.Event()
    rig = rig_with(compactor, [OVERFLOW], config=EngineConfig(max_turn_seconds=50))

    task = asyncio.create_task(rig.agent.run_turn("go"))
    await wait_until(compactor.started.is_set)
    await rig.clock.run_for(50)
    result = await task

    assert result.reason == "time_limit"
    assert rig.agent.history == (UserMessage.from_text("go"),)


async def test_without_a_compactor_nothing_is_compacted() -> None:
    rig = make_rig([OVERFLOW])

    result = await rig.agent.run_turn("go")

    assert result.reason == "context_overflow"
    assert result.detail is not None
    assert "start a new session" in result.detail
    assert rig.of(CompactionStarted) == []
    assert "compacting" not in loop_states(rig)


async def test_a_compaction_is_recorded_so_that_resume_loads_the_compacted_history(
    tmp_path: Path,
) -> None:
    store = SessionStore(tmp_path)
    header = SessionHeader(
        session_id=SESSION,
        created_at=CREATED_AT,
        model=MODEL,
        prefix=build_prefix(default_registry().specs()),
    )
    compactor = ScriptedCompactor([CompactionResult(SUMMARY)])
    rig = rig_with(
        compactor, [OVERFLOW, response("Carrying on.")], header=header, log=store.create(header)
    )

    await rig.agent.run_turn("continue")
    rig.agent.close()

    stored = store.load(SESSION)
    assert stored.messages == rig.agent.history
    assert stored.messages[:3] == SUMMARY
    assert len(stored.messages) == 4
    kinds = [json.loads(line)["record"] for line in store.path(SESSION).read_bytes().splitlines()]
    assert kinds == ["session", "message", "compaction", "message", "turn", "end"]
    # Appending continues after the compacted history, and a fork counts from it.
    resumed, log = store.resume(SESSION)
    assert log.message_count == 4
    log.close()
    assert resumed.messages == stored.messages
    assert store.fork(SESSION, type(SESSION)("ses_f"), created_at="x", upto=3).messages == SUMMARY


def test_history_replace_is_the_only_way_to_shrink() -> None:
    history = History(SUMMARY)

    history.replace(SUMMARY[:1])

    assert history.messages == SUMMARY[:1]
    assert history.append(SUMMARY[1]) == 1

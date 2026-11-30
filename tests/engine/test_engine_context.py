"""The loop with the context layer plugged in: masking, compaction, overflow guard.

Unit tests use ``ScriptedProvider``. The long session uses :class:`WorkloadModel`,
a fake that decides per request what to answer (the position of the summary
requests in a long run is what is being tested, so it cannot be scripted in
advance) and counts cached tokens like a server with a prompt cache.
"""

import dataclasses
import hashlib
import itertools
import json
from collections.abc import AsyncGenerator, Awaitable, Callable, Sequence
from pathlib import Path
from typing import Any, Final

import pytest
from engine_fixtures import (
    CREATED_AT,
    MODEL,
    SESSION,
    Rig,
    assert_valid_history,
    make_rig,
)

from atrox.context import (
    CACHE_BREAK,
    COMPACTION_STOPPED,
    PROMPT_SHRANK,
    CompactionSettings,
    ContextBudget,
    ContextManager,
    is_stub,
    split_handoff,
)
from atrox.core import (
    AssistantMessage,
    ContextConfig,
    ContextLengthExceeded,
    EngineConfig,
    Message,
    TextPart,
    ToolCallId,
    ToolCallPart,
    ToolMessage,
    ToolResult,
    ToolSpec,
    Usage,
    UserMessage,
    canonical_json,
)
from atrox.engine import (
    NOTE_PREFIX,
    Agent,
    ContextHooks,
    LoopState,
    MaskResult,
    SessionHeader,
    SessionStore,
    build_prefix,
)
from atrox.events import (
    CompactionCompleted,
    CompactionFailed,
    CompactionStarted,
    ContextBudgetUpdated,
    ContextMaskApplied,
    ErrorEvent,
    WarningEvent,
)
from atrox.providers import (
    QWEN3,
    Finish,
    FinishReason,
    StreamItem,
    StreamSettings,
    TextDelta,
    ToolCallComplete,
    UsageReport,
    estimate_request_tokens,
)
from atrox.providers.fake import Fail, RawToolCall, RecordedCall, ScriptStep, response
from atrox.providers.toolcalls import parse_native_call
from atrox.providers.wire import build_request
from atrox.tools import BaseTool, ToolContext, default_registry

SUMMARY: Final[str] = """\
## Goal
Fetch every item the user listed and report when all are fetched.

## Done
- Items fetched so far, each with exit 0.

## Current state
Fetching the items in order; the last fetch succeeded.

## Decisions
- Fetch one item per step.

## Errors & dead ends
(nothing)

## Next steps
1. Fetch the next item.

## Key references
- The fetch tool; item numbers increase by one.

## File findings
(nothing)
"""

# A small window, so thresholds are reached quickly: about 8.3K of history.
SMALL: Final[ContextConfig] = ContextConfig(
    window_tokens=12_000,
    output_reserve=1_000,
    slack_tokens=500,
    summary_max_tokens=400,
)


class FetchTool(BaseTool):
    """Returns 30 lines that name the item it was asked for."""

    def __init__(self) -> None:
        super().__init__(
            ToolSpec(
                name="fetch",
                description="Fetch an item.",
                parameters={
                    "type": "object",
                    "properties": {"value": {"type": "string"}},
                    "additionalProperties": False,
                },
            ),
            read_only=True,
        )

    async def _run(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        item = args.get("value", "")
        return ToolResult.ok("\n".join(f"item {item} line {n:03d} of the data" for n in range(30)))


def fetch(item: int) -> RawToolCall:
    return RawToolCall("fetch", json.dumps({"value": str(item)}))


def with_context(
    rig: Rig, *, settings: CompactionSettings | None = None, **kwargs: Any
) -> ContextManager:
    """Give the rig's agent the real context hooks."""
    manager = ContextManager(
        rig.deps.provider, rig.bus, rig.clock, rig.deps.context, settings=settings
    )
    hooks = ContextHooks(manager)
    rig.deps = dataclasses.replace(rig.deps, compactor=hooks, masker=hooks, sizer=hooks)
    rig.agent = Agent(rig.deps, rig.header, **kwargs)
    return manager


def worked(steps: int) -> list[Message]:
    """A history of ``steps`` fetches, as the loop would have written it."""
    history: list[Message] = [UserMessage.from_text("Fetch items 1 to 100.")]
    for item in range(1, steps + 1):
        call = ToolCallPart(
            id=ToolCallId(f"old_{item}"),
            name="fetch",
            arguments=json.dumps({"value": str(item)}),
            parsed={"value": str(item)},
        )
        text = "\n".join(f"item {item} line {n:03d} of the data" for n in range(30))
        history += [
            AssistantMessage(content=(TextPart(text=f"Fetching {item}."), call)),
            ToolMessage.from_text(call.id, text),
        ]
    return history


def stubs(messages: Sequence[Message]) -> int:
    return sum(isinstance(m, ToolMessage) and is_stub(m.text) for m in messages)


# --- the pieces fit ------------------------------------------------------------------


def test_the_context_layer_knows_the_engines_note_prefix() -> None:
    assert CompactionSettings().note_prefix == NOTE_PREFIX


def test_the_history_budget_leaves_the_slack_free() -> None:
    rig = make_rig([], context=SMALL)
    prefix = rig.provider.count_tokens((rig.agent.prefix.system,), rig.agent.prefix.tools)

    budget = ContextBudget.from_config(SMALL, prefix_tokens=prefix)

    assert budget.history_tokens == 12_000 - 1_000 - 500 - prefix


# --- the mask hook ------------------------------------------------------------------


class ScriptedMasker:
    def __init__(self, answers: list[MaskResult | Exception | None]) -> None:
        self.answers = answers
        self.asked: list[tuple[int, int, int]] = []

    def mask(
        self, history: tuple[Message, ...], history_tokens: int, history_budget_tokens: int
    ) -> MaskResult | None:
        self.asked.append((len(history), history_tokens, history_budget_tokens))
        answer = self.answers.pop(0) if self.answers else None
        if isinstance(answer, Exception):
            raise answer
        return answer


def rig_with_masker(
    masker: ScriptedMasker, scripts: Sequence[Sequence[ScriptStep]], **kwargs: Any
) -> Rig:
    rig = make_rig(scripts, extra_tools=[FetchTool()], **kwargs)
    rig.deps = dataclasses.replace(rig.deps, masker=masker)
    rig.agent = Agent(
        rig.deps, rig.header, history=kwargs.get("history", ()), log=kwargs.get("log")
    )
    return rig


async def test_the_masker_is_asked_before_every_request_and_its_answer_applied(
    tmp_path: Path,
) -> None:
    history = worked(3)
    masked = list(history)
    masked[2] = ToolMessage.from_text(ToolCallId("old_1"), "[output of fetch: 30 lines, not saved]")
    masker = ScriptedMasker(
        [MaskResult(messages=[*masked, UserMessage.from_text("go on")], masked_results=1)]
    )
    store = SessionStore(tmp_path)
    header = SessionHeader(
        session_id=SESSION,
        created_at=CREATED_AT,
        model=MODEL,
        prefix=build_prefix(default_registry().extended([FetchTool()]).specs()),
        workspace="/workspace",
    )
    log = store.create(header)
    rig = rig_with_masker(
        masker,
        [response(tool_calls=[fetch(4)]), response("Done.")],
        history=history,
        header=header,
        log=log,
    )

    result = await rig.agent.run_turn("go on")

    assert result.completed
    assert [asked[0] for asked in masker.asked] == [8, 10]
    assert (
        masker.asked[0][2]
        == ContextBudget.from_config(
            ContextConfig(),
            prefix_tokens=rig.provider.count_tokens(
                (rig.agent.prefix.system,), rig.agent.prefix.tools
            ),
        ).history_tokens
    )
    (applied,) = rig.of(ContextMaskApplied)
    assert applied.masked_results == 1
    assert applied.tokens_after < applied.tokens_before == masker.asked[0][1]
    # The very next request already has the stub.
    assert rig.requests()[0][3] == masked[2]
    assert rig.agent.history[2] == masked[2]
    # The masked history is what a resumed session loads.
    rig.agent.close()
    stored, resumed_log = store.resume(SESSION)
    resumed_log.close()
    assert tuple(stored.messages) == rig.agent.history


async def test_a_masker_that_raises_is_reported_and_the_turn_goes_on() -> None:
    masker = ScriptedMasker([RuntimeError("ledger broke")])
    rig = rig_with_masker(masker, [response("Done.")])

    result = await rig.agent.run_turn("go")

    assert result.completed
    (error,) = rig.of(ErrorEvent)
    assert (error.code, error.message) == ("context.mask_failed", "ledger broke")
    assert rig.of(ContextMaskApplied) == []


async def test_a_masked_history_that_is_not_valid_is_refused() -> None:
    history = worked(2)
    masker = ScriptedMasker(
        [
            MaskResult(messages=history[:-1], masked_results=1),  # a result is missing
            MaskResult(
                messages=(*history[:3], *history[3:-1], history[1], history[-1]), masked_results=1
            ),
        ]
    )
    rig = rig_with_masker(
        masker, [response(tool_calls=[fetch(3)]), response("Done.")], history=history
    )

    result = await rig.agent.run_turn("go on")

    assert result.completed
    assert [w.code for w in rig.of(WarningEvent)] == ["context.mask_rejected"] * 2
    assert rig.of(ContextMaskApplied) == []
    assert rig.agent.history[: len(history)] == tuple(history)


# --- masking with the real context manager ------------------------------------------


async def test_old_tool_results_are_masked_in_one_batch_at_the_threshold() -> None:
    history = worked(19)
    rig = make_rig(
        [response(tool_calls=[fetch(18)]), response("Done.")],
        context=SMALL,
        extra_tools=[FetchTool()],
    )
    with_context(rig, history=history)

    result = await rig.agent.run_turn("carry on")

    assert result.completed
    (applied,) = rig.of(ContextMaskApplied)
    # 19 results in the history: all but the most recent are masked, once. Of the
    # last six only five fit the recent-results budget of this small window.
    assert applied.masked_results == 14
    assert applied.tokens_after < applied.tokens_before
    assert stubs(rig.requests()[0]) == 14
    first = rig.requests()[0][3]
    assert isinstance(first, ToolMessage)
    assert first.text == (
        '[output of fetch {"value": "1"}: 30 lines, not saved; run the call again if you need it]'
    )
    # The second request did not move the mask: same stubs, history only appended to.
    assert rig.requests()[1][: len(rig.requests()[0])] == rig.requests()[0]
    assert rig.of(CompactionStarted) == []
    assert rig.agent.history[-4] == UserMessage.from_text("carry on")
    assert_valid_history(rig.agent.history)


async def test_stubs_name_the_spilled_file_of_outputs_seen_in_this_session() -> None:
    scripts = [response(tool_calls=[fetch(item)]) for item in range(1, 21)]
    rig = make_rig([*scripts, response("Done.")], context=SMALL, extra_tools=[FetchTool()])
    with_context(rig)

    result = await rig.agent.run_turn("Fetch items 1 to 20.")

    assert result.completed
    assert rig.of(ContextMaskApplied)
    first = rig.tool_messages()[0]
    assert is_stub(first.text)
    assert first.text.startswith(
        '[output of fetch {"value": "1"}: 30 lines → /workspace/.agent/logs/out/'
    )
    assert first.text.endswith(".log]")


# --- compaction with the real context manager ---------------------------------------


async def test_the_history_is_compacted_at_the_threshold_and_the_turn_goes_on() -> None:
    # Over the compaction threshold, and small enough that the summary request (the
    # history and the instruction) still fits the window with its margin.
    history = worked(25)
    rig = make_rig(
        [response(SUMMARY), response(tool_calls=[fetch(26)]), response("Done.")],
        context=SMALL,
        extra_tools=[FetchTool()],
    )
    # No masking here: a mask minimum that cannot be met.
    rig.deps = dataclasses.replace(
        rig.deps, context=SMALL.model_copy(update={"mask_min_freed_tokens": 10**9})
    )
    manager = with_context(rig, history=history)

    result = await rig.agent.run_turn("carry on")

    assert (result.completed, result.steps) == (True, 2)
    (started,) = rig.of(CompactionStarted)
    (completed,) = rig.of(CompactionCompleted)
    assert started.trigger == "threshold"
    assert completed.tokens_after < completed.tokens_before == started.tokens_before
    assert completed.summary_tokens > 0
    summary_request, work_request, _ = rig.requests()
    # The summary request is the history plus the instruction, joined to the user's message.
    assert summary_request[1 : len(history) + 1] == tuple(history)
    last = summary_request[-1]
    assert isinstance(last, UserMessage)
    assert last.text.startswith("carry on\n\n[system note] The context window is almost full")
    # The next request is prefix + task and handoff + the last turns.
    opening = work_request[1]
    assert isinstance(opening, UserMessage)
    task, handoff = split_handoff(opening.text)
    assert task == "Fetch items 1 to 100."
    assert handoff is not None
    assert handoff.number == 1
    assert work_request[-1] == UserMessage.from_text("carry on")
    assert work_request[0] is rig.agent.prefix.system
    assert manager.consecutive_failures == 0
    assert_valid_history(rig.agent.history)


async def test_a_refused_request_is_compacted_with_a_reduced_summary_input() -> None:
    history = worked(12)
    overflow = [Fail(ContextLengthExceeded("prompt too long", status_code=400))]
    rig = make_rig([overflow, response(SUMMARY), response("Done.")], extra_tools=[FetchTool()])
    with_context(rig, history=history)

    result = await rig.agent.run_turn("carry on")

    assert result.completed
    assert rig.of(CompactionStarted)[0].trigger == "context_exceeded"
    assert rig.of(ErrorEvent)[0].code == "context.length_exceeded"
    refused, summary_request, retried = rig.requests()
    assert stubs(refused) == 0
    # The model is not shown the prompt the server has just refused.
    assert stubs(summary_request) == 6
    assert rig.provider.count_tokens(summary_request, ()) < rig.provider.count_tokens(refused, ())
    assert isinstance(retried[1], UserMessage)
    assert "<summary>" in retried[1].text
    assert rig.of(CompactionCompleted)


async def test_two_bad_summaries_stop_compaction_and_say_so() -> None:
    history = worked(23)  # over the compaction threshold, under the request limit
    bad = response("Carrying on with the fetches.")
    work = [response(tool_calls=[fetch(item)]) for item in (41, 42, 43)]
    rig = make_rig(
        [bad, work[0], bad, work[1], work[2], response("Done.")],
        context=SMALL,
        extra_tools=[FetchTool()],
    )
    rig.deps = dataclasses.replace(
        rig.deps, context=SMALL.model_copy(update={"mask_min_freed_tokens": 10**9})
    )
    manager = with_context(rig, history=history)

    result = await rig.agent.run_turn("carry on")

    assert result.completed
    failed = rig.of(CompactionFailed)
    assert [e.consecutive_failures for e in failed] == [1, 2]
    assert failed[0].reason.startswith("CompactionError: the summary is missing the sections Goal")
    stopped = [e for e in rig.of(ErrorEvent) if e.code == COMPACTION_STOPPED]
    assert len(stopped) == 1
    assert manager.stopped
    # Exactly two summary requests were made, however long the turn went on.
    assert len(rig.provider.calls) == 6
    assert rig.agent.history[: len(history)] == tuple(history)


# --- never over the limit -----------------------------------------------------------


async def test_a_history_over_the_limit_is_not_sent() -> None:
    rig = make_rig([], context=SMALL, extra_tools=[FetchTool()], history=worked(60))

    result = await rig.agent.run_turn("carry on")

    assert (result.reason, result.state) == ("context_overflow", LoopState.FAILED)
    assert rig.provider.calls == []
    error = rig.of(ErrorEvent)[0]
    assert error.code == "context.length_exceeded"
    assert "the request was not sent" in error.message
    assert result.detail is not None
    assert "12000 tokens configured" in result.detail


async def test_a_history_over_the_limit_is_compacted_instead_of_sent() -> None:
    history = worked(60)
    rig = make_rig([response(SUMMARY), response("Done.")], context=SMALL, extra_tools=[FetchTool()])
    rig.deps = dataclasses.replace(
        rig.deps, context=SMALL.model_copy(update={"mask_min_freed_tokens": 10**9})
    )
    # Compaction on the threshold has been given up; the guard is what is left.
    manager = with_context(
        rig, settings=CompactionSettings(max_consecutive_failures=0), history=history
    )
    assert manager.stopped

    result = await rig.agent.run_turn("carry on")

    assert result.completed
    assert [e.trigger for e in rig.of(CompactionStarted)] == ["context_exceeded"]
    summary_request, work_request = rig.requests()
    budget = ContextBudget.from_config(
        SMALL,
        prefix_tokens=rig.provider.count_tokens((rig.agent.prefix.system,), rig.agent.prefix.tools),
    )
    assert rig.provider.count_tokens(summary_request[1:], ()) <= budget.request_limit
    assert rig.provider.count_tokens(work_request[1:], ()) <= budget.history_tokens


# --- a long session -----------------------------------------------------------------


class WorkloadModel:
    """A model that fetches item after item, writes a summary when asked, and
    reports usage like a server with a prompt cache.

    The server "counts" 1.25 times what the harness estimates, so the test also
    covers thresholds that follow server-reported usage.
    """

    def __init__(self, items: int) -> None:
        self.items = items
        self.calls: list[RecordedCall] = []
        self.summary_calls: list[int] = []
        self.reported: list[int] = []
        self._fetched = 0
        self._cached: tuple[Message, ...] = ()

    def _usage(self, messages: Sequence[Message], tools: Sequence[ToolSpec]) -> Usage:
        shared = 0
        for ours, theirs in zip(messages, self._cached, strict=False):
            if ours != theirs:
                break
            shared += 1
        self._cached = tuple(messages)
        prompt = estimate_request_tokens(messages, tools) * 5 // 4
        cached = estimate_request_tokens(messages[:shared], tools if shared else ()) * 5 // 4
        self.reported.append(prompt)
        return Usage(input_tokens=prompt, output_tokens=30, cached_input_tokens=cached)

    async def stream(
        self, messages: Sequence[Message], tools: Sequence[ToolSpec], *, settings: StreamSettings
    ) -> AsyncGenerator[StreamItem, None]:
        self.calls.append(RecordedCall(tuple(messages), tuple(tools), settings))
        usage = self._usage(messages, tools)
        last = messages[-1]
        if isinstance(last, UserMessage) and "The context window is almost full" in last.text:
            self.summary_calls.append(len(self.calls) - 1)
            yield TextDelta(SUMMARY)
            yield UsageReport(usage)
            yield Finish(FinishReason.STOP, "stop")
            return
        if self._fetched >= self.items:
            yield TextDelta(f"All {self.items} items fetched.")
            yield UsageReport(usage)
            yield Finish(FinishReason.STOP, "stop")
            return
        self._fetched += 1
        arguments = json.dumps({"value": str(self._fetched)})
        yield ToolCallComplete(
            index=0,
            id=ToolCallId(f"fetch_{self._fetched}"),
            call=parse_native_call("fetch", arguments, tools),
        )
        yield UsageReport(usage)
        yield Finish(FinishReason.TOOL_CALLS, "tool_calls")

    def count_tokens(self, messages: Sequence[Message], tools: Sequence[ToolSpec]) -> int:
        return estimate_request_tokens(messages, tools)

    async def close(self) -> None:
        return None


async def test_a_long_session_goes_through_several_compactions_and_stays_in_budget() -> None:
    items = 150
    model = WorkloadModel(items)
    rig = make_rig([], context=SMALL, extra_tools=[FetchTool()], config=EngineConfig(max_steps=400))
    rig.deps = dataclasses.replace(rig.deps, provider=model)
    manager = with_context(rig)
    task = f"Fetch items 1 to {items}, one per step, then say that all are fetched."

    result = await rig.agent.run_turn(task)
    manager.poll()

    assert (result.reason, result.steps) == ("completed", items + 1)
    assert result.text == f"All {items} items fetched."
    masks, compactions = rig.of(ContextMaskApplied), rig.of(CompactionCompleted)
    assert len(compactions) >= 2
    assert len(masks) >= 2
    assert rig.of(CompactionFailed) == []
    assert len(model.summary_calls) == len(compactions)

    # Never over budget: not by the harness's estimate, and not by the server's count.
    updates = rig.of(ContextBudgetUpdated)
    assert len(updates) == items + 1
    budget = updates[0].history_budget_tokens
    assert all(update.history_budget_tokens == budget for update in updates)
    assert max(manager.used_tokens(update.history_tokens) for update in updates) <= budget
    assert max(model.reported) <= SMALL.window_tokens - SMALL.output_reserve
    # Compaction really was needed: without it the history would be far over.
    assert sum(c.tokens_before - c.tokens_after for c in compactions) > budget
    # After each compaction the history is small again, well below the mask threshold.
    assert all(c.tokens_after < budget * 6 // 10 for c in compactions)

    # Every summary request extends the request before it: the cached prompt is reused.
    for position in model.summary_calls:
        before, asked = model.calls[position - 1], model.calls[position]
        assert asked.messages[: len(before.messages)] == before.messages
        assert asked.tools == before.tools
    # The first summary is written, the later ones are updates of it.
    kinds = ["Update that summary" in model.calls[p].messages[-1].text for p in model.summary_calls]
    assert kinds == [False] + [True] * (len(kinds) - 1)

    # The history at the end: the task, word for word, and the latest handoff.
    opening = rig.agent.history[0]
    assert isinstance(opening, UserMessage)
    found_task, handoff = split_handoff(opening.text)
    assert found_task == task
    assert handoff is not None
    assert handoff.number == len(compactions)
    assert opening.text.count("<handoff ") == 1
    assert handoff.facts.outputs  # spill files of fetches that are long gone
    assert_valid_history(rig.agent.history)

    # The only cache breaks are the ones masking and compaction caused.
    warnings = [w.code for w in rig.of(WarningEvent)]
    assert CACHE_BREAK not in warnings
    assert PROMPT_SHRANK not in warnings
    stats = manager.cache.stats
    assert stats.unexpected_breaks == 0
    assert stats.expected_breaks == len(masks) + len(compactions)
    assert stats.requests == items + 1
    # Outside those breaks, each request only read what was new.
    assert stats.cached_tokens > stats.processed_tokens


async def test_masking_is_rare_on_a_32k_window() -> None:
    # Every masking is a full prompt re-read on a hybrid local model (35 to 45 s at
    # 40K tokens), so it may only happen when it frees enough of the history
    # budget (18 %, issue #81), and never within ten requests of the last one.
    items = 250
    model = WorkloadModel(items)
    context = ContextConfig(window_tokens=32_768)
    rig = make_rig(
        [], context=context, extra_tools=[FetchTool()], config=EngineConfig(max_steps=400)
    )
    rig.deps = dataclasses.replace(rig.deps, provider=model)
    manager = with_context(rig)

    result = await rig.agent.run_turn(f"Fetch items 1 to {items}, one per step.")
    manager.poll()

    assert result.completed
    requests = 0
    rewrites: list[int] = []
    masks: list[ContextMaskApplied] = []
    budget = 0
    for event in rig.events():
        if isinstance(event, ContextBudgetUpdated):
            requests += 1
            budget = event.history_budget_tokens
        elif isinstance(event, ContextMaskApplied):
            masks.append(event)
            rewrites.append(requests)
        elif isinstance(event, CompactionCompleted):
            rewrites.append(requests)
    assert requests == items + 1
    assert masks
    assert rig.of(CompactionCompleted)
    # Rare: at most one masking per 15 requests on average here ...
    assert len(masks) * 15 <= requests
    # ... never two rewrites of the history within ten requests ...
    gaps = [later - earlier for earlier, later in itertools.pairwise(rewrites)]
    assert min(gaps) >= context.mask_min_interval_requests
    # ... and each one frees at least the minimum gain.
    minimum = manager.budget(budget).mask_min_freed
    assert minimum >= budget * 18 // 100
    assert all(
        manager.used_tokens(mask.tokens_before - mask.tokens_after) >= minimum for mask in masks
    )
    assert manager.cache.stats.unexpected_breaks == 0
    assert max(model.reported) <= context.window_tokens - context.output_reserve


# --- review regressions ---------------------------------------------------------------


class DoublingSizer:
    """A server that counts twice what the harness estimates."""

    def used_tokens(self, estimated_tokens: int) -> int:
        return estimated_tokens * 2


async def test_the_overflow_guard_uses_the_calibrated_size() -> None:
    history = worked(15)
    rig = make_rig([response("Done.")], context=SMALL, extra_tools=[FetchTool()], history=history)
    prompt = rig.provider.count_tokens((rig.agent.prefix.system, *history), rig.agent.prefix.tools)
    limit = SMALL.window_tokens - SMALL.output_reserve
    # By the estimate the prompt fits easily; by the server's count it does not.
    assert prompt < limit < prompt * 2
    rig.deps = dataclasses.replace(rig.deps, sizer=DoublingSizer())
    rig.agent = Agent(rig.deps, rig.header, history=history)

    result = await rig.agent.run_turn("carry on")

    assert result.reason == "context_overflow"
    assert rig.provider.calls == []
    assert "the request was not sent" in rig.of(ErrorEvent)[0].message


async def test_a_task_too_long_to_compact_fails_once_and_nothing_goes_over_the_limit() -> None:
    # A task of more than half the history budget, a server that counts 1.25 times
    # the estimate, and so a compactor that gives up. Before the fix this session
    # compacted every few steps for ever; and once compaction had stopped, the
    # guard compared raw estimates and let prompts through that were over the
    # window by the server's count.
    task = "Fetch items 1 to 60, one per step.\n" + "background line of the brief\n" * 600
    model = WorkloadModel(60)
    rig = make_rig([], context=SMALL, extra_tools=[FetchTool()], config=EngineConfig(max_steps=200))
    rig.deps = dataclasses.replace(rig.deps, provider=model)
    manager = with_context(rig)

    result = await rig.agent.run_turn(task)

    assert result.reason == "context_overflow"
    assert rig.of(CompactionCompleted) == []
    failed = rig.of(CompactionFailed)
    # One attempt before there was anything to remove, two that found the task too
    # long (the second of them when the context was full).
    assert len(failed) == 3
    assert "only the latest model turn" in failed[0].reason
    assert all("over the target of" in event.reason for event in failed[1:])
    assert [e.code for e in rig.of(ErrorEvent)].count(COMPACTION_STOPPED) == 1
    assert manager.stopped
    # Not one summary was generated for a compaction that could not work.
    assert model.summary_calls == []
    # By the server's own count, no request left less than the output reserve.
    assert model.reported
    assert max(model.reported) <= SMALL.window_tokens - SMALL.output_reserve
    # The turn ended because the next request would have been over, not after it was.
    assert result.steps == len(model.reported) < 20


# --- issue #81: a margin on every request -----------------------------------------------


class ScaledSizer:
    """A server that counts ``factor`` times the harness's estimate (changeable)."""

    def __init__(self, factor: float = 1.0) -> None:
        self.factor = factor

    def used_tokens(self, estimated_tokens: int) -> int:
        return int(estimated_tokens * self.factor)


async def test_a_prompt_inside_the_margin_is_not_sent() -> None:
    history = worked(15)
    rig = make_rig([response("Done.")], context=SMALL, extra_tools=[FetchTool()], history=history)
    prefix = rig.provider.count_tokens((rig.agent.prefix.system,), rig.agent.prefix.tools)
    estimate = prefix + rig.provider.count_tokens(history, ())
    budget = ContextBudget.from_config(SMALL, prefix_tokens=prefix)
    # Scaled so the next prompt lands between the limit minus the margin and the limit.
    target = budget.prompt_limit - budget.prompt_margin // 2
    rig.deps = dataclasses.replace(rig.deps, sizer=ScaledSizer(target / (estimate + 20)))
    rig.agent = Agent(rig.deps, rig.header, history=history)

    result = await rig.agent.run_turn("carry on")

    assert result.reason == "context_overflow"
    assert rig.provider.calls == []
    error = rig.of(ErrorEvent)[0]
    assert f"a margin of {budget.prompt_margin} kept free" in error.message


async def test_a_handoff_request_that_would_not_fit_is_not_sent() -> None:
    sizer = ScaledSizer()
    rig = make_rig([response("Done.")], context=SMALL, extra_tools=[FetchTool()])
    rig.deps = dataclasses.replace(rig.deps, sizer=sizer)
    rig.agent = Agent(rig.deps, rig.header)
    await rig.agent.run_turn("hello")
    calls = len(rig.provider.calls)
    sizer.factor = 100.0

    with pytest.raises(ContextLengthExceeded, match="handoff request"):
        await rig.agent._ask_model("Update progress.md.")

    assert len(rig.provider.calls) == calls


# --- prompt-cache determinism (issue #91) -------------------------------------------
#
# The context layer's lifecycles (the compaction gate, the masking cadence, the
# engine's per-turn compaction retries) became explicit state machines in the last
# pass of the lifecycle audit. A local server only reuses its cached prompt if every
# request extends the one before byte for byte, so that refactoring must not change
# a single byte of what is sent. These sessions go through masking, compaction,
# failed compactions, compaction given up and the overflow guard; the digests of
# their request bodies (as the chat-completions client would send them) were
# recorded on main before the refactoring (12088e1).


def _body_digest(calls: Sequence[RecordedCall]) -> str:
    digest = hashlib.sha256()
    for call in calls:
        request = build_request(
            call.messages, call.tools, model=MODEL, profile=QWEN3, settings=call.settings
        )
        digest.update(canonical_json(request).encode("utf-8"))
        digest.update(b"\n")
    return f"{len(calls)}:{digest.hexdigest()}"


async def _long_session() -> Sequence[RecordedCall]:
    model = WorkloadModel(150)
    rig = make_rig([], context=SMALL, extra_tools=[FetchTool()], config=EngineConfig(max_steps=400))
    rig.deps = dataclasses.replace(rig.deps, provider=model)
    with_context(rig)
    await rig.agent.run_turn("Fetch items 1 to 150, one per step, then say that all are fetched.")
    return model.calls


async def _masking_cadence() -> Sequence[RecordedCall]:
    model = WorkloadModel(250)
    context = ContextConfig(window_tokens=32_768)
    rig = make_rig(
        [], context=context, extra_tools=[FetchTool()], config=EngineConfig(max_steps=400)
    )
    rig.deps = dataclasses.replace(rig.deps, provider=model)
    with_context(rig)
    await rig.agent.run_turn("Fetch items 1 to 250, one per step.")
    return model.calls


async def _too_long_to_compact() -> Sequence[RecordedCall]:
    task = "Fetch items 1 to 60, one per step.\n" + "background line of the brief\n" * 600
    model = WorkloadModel(60)
    rig = make_rig([], context=SMALL, extra_tools=[FetchTool()], config=EngineConfig(max_steps=200))
    rig.deps = dataclasses.replace(rig.deps, provider=model)
    with_context(rig)
    await rig.agent.run_turn(task)
    return model.calls


async def _bad_summaries() -> Sequence[RecordedCall]:
    bad = response("Carrying on with the fetches.")
    work = [response(tool_calls=[fetch(item)]) for item in (41, 42, 43)]
    rig = make_rig(
        [bad, work[0], bad, work[1], work[2], response("Done.")],
        context=SMALL,
        extra_tools=[FetchTool()],
    )
    rig.deps = dataclasses.replace(
        rig.deps, context=SMALL.model_copy(update={"mask_min_freed_tokens": 10**9})
    )
    with_context(rig, history=worked(23))
    await rig.agent.run_turn("carry on")
    return rig.provider.calls


async def _refused_request() -> Sequence[RecordedCall]:
    overflow = [Fail(ContextLengthExceeded("prompt too long", status_code=400))]
    rig = make_rig([overflow, response(SUMMARY), response("Done.")], extra_tools=[FetchTool()])
    with_context(rig, history=worked(12))
    await rig.agent.run_turn("carry on")
    return rig.provider.calls


async def _overflow_after_giving_up() -> Sequence[RecordedCall]:
    rig = make_rig([response(SUMMARY), response("Done.")], context=SMALL, extra_tools=[FetchTool()])
    rig.deps = dataclasses.replace(
        rig.deps, context=SMALL.model_copy(update={"mask_min_freed_tokens": 10**9})
    )
    with_context(rig, settings=CompactionSettings(max_consecutive_failures=0), history=worked(60))
    await rig.agent.run_turn("carry on")
    return rig.provider.calls


RECORDED_SESSIONS: Final[dict[str, tuple[Callable[[], Awaitable[Sequence[RecordedCall]]], str]]] = {
    "long_session": (
        _long_session,
        "161:8294484b6a77fd8672c76a9a09d2cc99adbc8cff7c772a8be82ca73172985107",
    ),
    "masking_cadence": (
        _masking_cadence,
        "252:e60c1c140ef30eed875cccd5319876ad705f2cb8367ec70230b2e1b34fd512f7",
    ),
    "too_long_to_compact": (
        _too_long_to_compact,
        "3:5bca63144a988552c32a1f5220bba24788184e708229277b41ff3e6ddee83664",
    ),
    "bad_summaries": (
        _bad_summaries,
        "6:c0e40171753b25d794703593b049c0195623d06c3dd834afa287105706035455",
    ),
    "refused_request": (
        _refused_request,
        "3:256cffe11c4377e4e2558ac52f0d6362a703d5ea253e9f03b42ca453fd9ad82c",
    ),
    "overflow_after_giving_up": (
        _overflow_after_giving_up,
        "2:4eb385be6d5885759d8edec52593686f3d3167250668eefd11f7ecf75e048b86",
    ),
}
"""Each session, and the count and SHA-256 of its request bodies as recorded on main."""


@pytest.mark.parametrize("name", sorted(RECORDED_SESSIONS))
async def test_the_request_bodies_of_a_recorded_session_are_unchanged(name: str) -> None:
    run, expected = RECORDED_SESSIONS[name]

    calls = await run()

    assert _body_digest(calls) == expected

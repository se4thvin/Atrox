"""Shared helpers for the context tests: small histories and a wired-up manager."""

import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Final, TypeVar

from atrox.context import (
    CompactionJob,
    CompactionSettings,
    ContextManager,
    PreCompactionHook,
)
from atrox.core import (
    AssistantContentPart,
    AssistantMessage,
    ContextConfig,
    FakeClock,
    Message,
    ReasoningPart,
    SessionId,
    SystemMessage,
    TextPart,
    ToolCallId,
    ToolCallPart,
    ToolMessage,
    ToolSpec,
    TurnId,
    Usage,
    UserMessage,
)
from atrox.events import (
    ContextBudgetUpdated,
    Event,
    EventBus,
    ModelResponseComplete,
    ModelTimings,
    Subscription,
    ToolCallCompleted,
)
from atrox.providers import estimate_request_tokens
from atrox.providers.fake import ScriptedProvider, ScriptStep

E = TypeVar("E", bound=Event)

TURN: Final[TurnId] = TurnId("turn_test")
SYSTEM: Final[SystemMessage] = SystemMessage.from_text("You are a test agent.\n")
TOOLS: Final[tuple[ToolSpec, ...]] = (
    ToolSpec(
        name="bash",
        description="Run a command.",
        parameters={"type": "object", "properties": {"command": {"type": "string"}}},
    ),
)

SUMMARY_TEXT: Final[str] = """\
## Goal
Make the test suite of the parser package pass without changing the public API.

## Done
- Fixed the off-by-one in src/parser/lexer.py (checked with pytest tests/test_lexer.py).

## Current state
tests/test_grammar.py still has 2 failures; last run: pytest -q, exit 1.

## Decisions
- Keep the recursive descent parser; a table-driven one was rejected as too large a change.

## Errors & dead ends
- pip install parsy failed (no network); do not retry.

## Next steps
1. Fix the precedence table in src/parser/grammar.py.
2. Run pytest -q again.

## Key references
- src/parser/grammar.py:120 (precedence table)

## File findings
- src/parser/grammar.py: the grammar; the precedence table at l.120 is wrong.
"""


def count(messages: Sequence[Message]) -> int:
    """The token counter the fake provider uses."""
    return estimate_request_tokens(messages)


def user(text: str) -> UserMessage:
    return UserMessage.from_text(text)


def tool_call(call_id: str, name: str, **arguments: Any) -> ToolCallPart:
    return ToolCallPart(
        id=ToolCallId(call_id), name=name, arguments=json.dumps(arguments), parsed=arguments
    )


def assistant(
    text: str = "",
    *calls: ToolCallPart,
    reasoning: str = "",
    signature: str | None = None,
) -> AssistantMessage:
    parts: list[AssistantContentPart] = []
    if reasoning or signature:
        parts.append(ReasoningPart(text=reasoning, signature=signature))
    if text:
        parts.append(TextPart(text=text))
    parts.extend(calls)
    return AssistantMessage(content=tuple(parts))


def result(call_id: str, text: str, *, is_error: bool = False) -> ToolMessage:
    return ToolMessage.from_text(ToolCallId(call_id), text, is_error=is_error)


def lines(n: int, label: str = "line") -> str:
    """``n`` numbered lines of about 30 bytes each."""
    return "\n".join(f"{label} {index:04d} of the output here" for index in range(1, n + 1))


def step(
    number: int, *, tool: str = "bash", output: str | None = None, **arguments: Any
) -> list[Message]:
    """One model step: an assistant message with one call, and its result."""
    call_id = f"call_{number}"
    args = arguments or {"command": f"run step {number}"}
    text = output if output is not None else lines(40, f"step{number}")
    return [
        assistant(f"Step {number}.", tool_call(call_id, tool, **args)),
        result(call_id, text),
    ]


def session(
    steps: int, *, task: str = "Fix the parser tests.", output_lines: int = 40
) -> list[Message]:
    """A task followed by ``steps`` bash steps."""
    history: list[Message] = [user(task)]
    for number in range(1, steps + 1):
        history.extend(step(number, output=lines(output_lines, f"step{number}")))
    return history


def assert_valid(messages: Sequence[Message]) -> None:
    """Every tool call is answered, and every result has its call just before."""
    open_calls: list[str] = []
    for message in messages:
        if isinstance(message, ToolMessage):
            assert message.tool_call_id in open_calls, f"orphan result {message.tool_call_id}"
            open_calls.remove(message.tool_call_id)
            continue
        assert not open_calls, f"unanswered calls {open_calls}"
        if isinstance(message, AssistantMessage):
            open_calls = [call.id for call in message.tool_calls]
    assert not open_calls


@dataclass
class Bench:
    """A context manager wired to fakes."""

    manager: ContextManager
    provider: ScriptedProvider
    bus: EventBus
    clock: FakeClock
    config: ContextConfig
    _subscription: Subscription
    _seen: list[Event] = field(default_factory=list)

    def events(self) -> list[Event]:
        self._seen.extend(envelope.event for envelope in self._subscription.drain())
        return list(self._seen)

    def of(self, kind: type[E]) -> list[E]:
        return [event for event in self.events() if isinstance(event, kind)]

    def job(
        self,
        history: Sequence[Message],
        *,
        budget: int,
        trigger: Any = "threshold",
    ) -> CompactionJob:
        return CompactionJob(
            trigger=trigger,
            system=SYSTEM,
            tools=TOOLS,
            history=tuple(history),
            history_budget_tokens=budget,
        )

    def report(
        self,
        *,
        estimated: int,
        reported: int | None,
        cached: int | None = None,
        finish: str = "stop",
        purpose: str = "turn",
    ) -> None:
        """Publish what the engine publishes around one model request.

        A turn request comes after a ``context.budget_updated``; a side request
        (``purpose`` ``"handoff"``) is made on top of the history without one.
        """
        if purpose == "turn":
            self.bus.publish(
                ContextBudgetUpdated(
                    window_tokens=self.config.window_tokens,
                    prefix_tokens=0,
                    history_tokens=estimated,
                    history_budget_tokens=estimated,
                )
            )
        self.bus.publish(
            ModelResponseComplete(
                turn_id=TURN,
                step=1,
                finish_reason=finish,
                usage=Usage(input_tokens=reported, cached_input_tokens=cached),
                timings=ModelTimings(total_ms=1),
                purpose=purpose,
            )
        )

    def tool_done(
        self, call_id: str, content: str, *, exit_code: int | None = 0, path: str | None = None
    ) -> None:
        self.bus.publish(
            ToolCallCompleted(
                turn_id=TURN,
                tool_call_id=ToolCallId(call_id),
                name="bash",
                is_error=False,
                content=content,
                raw_output_path=path,
                exit_code=exit_code,
                duration_ms=1,
            )
        )


def make_bench(
    scripts: Sequence[Sequence[ScriptStep]] = (),
    *,
    config: ContextConfig | None = None,
    settings: CompactionSettings | None = None,
    hook: PreCompactionHook | None = None,
) -> Bench:
    clock = FakeClock()
    provider = ScriptedProvider(scripts, clock=clock)
    bus = EventBus(SessionId("ses_context"), clock)
    subscription = bus.subscribe(name="test", maxsize=100_000)
    # The benches use small history budgets; the summary size of a 49K window
    # would not fit them.
    config = config if config is not None else ContextConfig(summary_max_tokens=1_500)
    manager = ContextManager(provider, bus, clock, config, settings=settings, hook=hook)
    return Bench(manager, provider, bus, clock, config, subscription)

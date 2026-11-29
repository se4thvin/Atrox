"""Shared helpers for the engine tests: a wired-up agent over fakes, and test tools."""

import asyncio
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Final, TypeVar

from atrox.context import MemoryOutputSink, OutputPipeline
from atrox.core import (
    ContextConfig,
    EngineConfig,
    FakeClock,
    IdGenerator,
    Message,
    SessionId,
    ToolMessage,
    ToolResult,
    ToolSpec,
)
from atrox.engine import (
    Agent,
    AgentDeps,
    ApprovalGate,
    HookRecorder,
    Hooks,
    SessionHeader,
    SessionLog,
    build_prefix,
)
from atrox.events import Event, EventBus, Subscription
from atrox.providers import QWEN3, ModelProfile
from atrox.providers.fake import ScriptedProvider, ScriptStep
from atrox.tools import BaseTool, Tool, ToolContext, ToolRegistry, default_registry
from atrox.tools.testing import FakeSandbox

E = TypeVar("E", bound=Event)

SESSION: Final[SessionId] = SessionId("ses_test")
CREATED_AT: Final[str] = "2026-11-28T12:00:00Z"
MODEL: Final[str] = "scripted-model"


def fixed_ids() -> IdGenerator:
    """Return a generator whose ids are the same on every run."""
    return IdGenerator(time_ms=lambda: 0, entropy=bytes)


def simple_spec(name: str, description: str = "A test tool.") -> ToolSpec:
    return ToolSpec(
        name=name,
        description=description,
        parameters={
            "type": "object",
            "properties": {"value": {"type": "string"}},
            "additionalProperties": False,
        },
    )


class StaticTool(BaseTool):
    """Returns a fixed result and counts its runs."""

    def __init__(
        self, name: str, result: ToolResult | None = None, *, read_only: bool = True
    ) -> None:
        super().__init__(simple_spec(name), read_only=read_only)
        self.result: Final[ToolResult] = result if result is not None else ToolResult.ok("ok")
        self.runs: list[dict[str, Any]] = []

    async def _run(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        self.runs.append(args)
        return self.result


class GateTool(BaseTool):
    """Blocks until released, so a test can act while the tool is running."""

    def __init__(self, name: str = "gate", *, read_only: bool = False) -> None:
        super().__init__(simple_spec(name), read_only=read_only)
        self.started: Final[asyncio.Event] = asyncio.Event()
        self.release: Final[asyncio.Event] = asyncio.Event()
        self.entered = 0
        self.finished = 0

    async def _run(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        self.entered += 1
        self.started.set()
        await self.release.wait()
        self.finished += 1
        return ToolResult.ok(f"gate passed: {args.get('value', '')}")


class BrokenTool(BaseTool):
    """Raises instead of returning an error result: a bug in a tool."""

    def __init__(self) -> None:
        super().__init__(simple_spec("broken"), read_only=True)

    async def _run(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        raise RuntimeError("tool bug")


class ClockTool(BaseTool):
    """Moves the fake clock forward, like a command that takes time."""

    def __init__(self, clock: FakeClock, seconds: float) -> None:
        super().__init__(simple_spec("wait"), read_only=False)
        self._clock: Final[FakeClock] = clock
        self._seconds: Final[float] = seconds

    async def _run(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        self._clock.advance(self._seconds)
        return ToolResult.ok("waited")


@dataclass
class Rig:
    """An agent wired to fakes, with everything a test wants to look at."""

    agent: Agent
    provider: ScriptedProvider
    sandbox: FakeSandbox
    bus: EventBus
    clock: FakeClock
    sink: MemoryOutputSink
    deps: AgentDeps
    header: SessionHeader
    _subscription: Subscription
    _seen: list[Event] = field(default_factory=list)

    def events(self) -> list[Event]:
        """Every event published so far, in order."""
        self._seen.extend(envelope.event for envelope in self._subscription.drain())
        return list(self._seen)

    def of(self, kind: type[E]) -> list[E]:
        return [event for event in self.events() if isinstance(event, kind)]

    def types(self) -> list[str]:
        return [event.type for event in self.events()]

    def tool_messages(self) -> list[ToolMessage]:
        return [m for m in self.agent.history if isinstance(m, ToolMessage)]

    def requests(self) -> list[tuple[Message, ...]]:
        return [call.messages for call in self.provider.calls]


def make_rig(  # noqa: PLR0913 - one keyword per thing a test may replace
    scripts: Iterable[Sequence[ScriptStep]],
    *,
    config: EngineConfig | None = None,
    files: Mapping[str, str] | None = None,
    extra_tools: Sequence[Tool] = (),
    registry: ToolRegistry | None = None,
    approval: ApprovalGate | None = None,
    history: Sequence[Message] = (),
    log: SessionLog | None = None,
    header: SessionHeader | None = None,
    clock: FakeClock | None = None,
    resumed: bool = False,
    first_seq: int = 1,
    context: ContextConfig | None = None,
    profile: ModelProfile | None = QWEN3,
    hooks: Callable[[EventBus], Hooks] | None = None,
    hook_recorder: HookRecorder | None = None,
) -> Rig:
    clock = clock if clock is not None else FakeClock()
    sandbox = FakeSandbox(files, clock=clock)
    tools = registry if registry is not None else default_registry().extended(extra_tools)
    provider = ScriptedProvider(scripts, clock=clock)
    header = (
        header
        if header is not None
        else SessionHeader(
            session_id=SESSION,
            created_at=CREATED_AT,
            model=MODEL,
            prefix=build_prefix(tools.specs()),
            profile="generic",
            workspace="/workspace",
        )
    )
    bus = EventBus(header.session_id, clock, first_seq=first_seq)
    subscription = bus.subscribe(name="test", maxsize=100_000)
    sink = MemoryOutputSink("/workspace/.agent/logs/out")
    context = context if context is not None else ContextConfig()
    deps = AgentDeps(
        provider=provider,
        registry=tools,
        tool_context=ToolContext(backend=sandbox.backend, clock=clock),
        pipeline=OutputPipeline(context, sink),
        bus=bus,
        clock=clock,
        ids=fixed_ids(),
        config=config if config is not None else EngineConfig(),
        context=context,
        approval=approval,
        profile=profile,
        hooks=hooks(bus) if hooks is not None else None,
        hook_recorder=hook_recorder,
    )
    agent = Agent(deps, header, history=history, log=log, resumed=resumed)
    return Rig(
        agent=agent,
        provider=provider,
        sandbox=sandbox,
        bus=bus,
        clock=clock,
        sink=sink,
        deps=deps,
        header=header,
        _subscription=subscription,
    )


async def wait_until(predicate: Callable[[], bool], *, timeout_s: float = 5.0) -> None:
    """Yield to the event loop (and to worker threads) until ``predicate`` holds."""
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout_s
    while not predicate():
        if loop.time() > deadline:
            raise AssertionError("condition not reached in time")
        await asyncio.sleep(0.001)


def assert_valid_history(messages: Sequence[Message]) -> None:
    """Every tool call is answered exactly once, before the next non-tool message."""
    open_calls: list[str] = []
    for message in messages:
        if isinstance(message, ToolMessage):
            assert message.tool_call_id in open_calls, f"unexpected result {message.tool_call_id}"
            open_calls.remove(message.tool_call_id)
            continue
        assert not open_calls, f"unanswered tool calls: {open_calls}"
        if message.role == "assistant":
            open_calls = [call.id for call in message.tool_calls]
    assert not open_calls, f"unanswered tool calls at the end: {open_calls}"

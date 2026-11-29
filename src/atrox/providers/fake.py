"""A scripted ``Provider`` for tests of the engine and everything above it.

No network and no model: each call to :meth:`ScriptedProvider.stream` plays the
next *script*, a sequence of steps written by the test. A step is

* any stream item (``TextDelta``, ``ReasoningDelta``, ``UsageReport``, ...), yielded
  as is;
* :class:`RawToolCall`: a tool call as a model would write it. It is parsed,
  repaired and validated against the tools of the call by the same code the real
  client uses, so tests exercise repair and invalid-call feedback for real;
* :class:`Delay`: sleep on the injected ``Clock`` (drive it with ``FakeClock``);
* :class:`Hold`: wait until the test sets an event. A test that has to act while
  a response streams (steer, queue, interrupt) holds the response open instead of
  racing a ``Delay`` on the system clock, whose window a slow machine can miss;
* :class:`Fail`: raise an error at that point, e.g. ``ProviderUnavailable``.

A script that does not end with a ``Finish`` gets one appended (``TOOL_CALLS`` if it
produced a tool call, else ``STOP``). :func:`response` builds the common scripts::

    provider = ScriptedProvider(
        [
            response(reasoning="Look first.", tool_calls=[RawToolCall("ls", '{"path": "."}')]),
            response("Done."),
        ]
    )

Every call is recorded in :attr:`ScriptedProvider.calls` for assertions.
"""

import asyncio
from collections.abc import AsyncGenerator, Iterable, Sequence
from dataclasses import dataclass
from typing import Final, TypeAlias

from atrox.core.clock import Clock
from atrox.core.ids import ToolCallId
from atrox.core.messages import Message, ToolSpec, Usage
from atrox.providers.base import (
    Finish,
    FinishReason,
    ReasoningDelta,
    StreamItem,
    StreamSettings,
    TextDelta,
    ToolCallComplete,
    ToolCallDelta,
    UsageReport,
)
from atrox.providers.tokens import estimate_request_tokens
from atrox.providers.toolcalls import parse_native_call

__all__ = [
    "Delay",
    "Fail",
    "Hold",
    "RawToolCall",
    "RecordedCall",
    "ScriptStep",
    "ScriptedProvider",
    "response",
]


@dataclass(frozen=True, slots=True)
class RawToolCall:
    """A tool call as the model would send it, parsed when the script is played.

    Attributes:
        name: The tool name the "model" wrote.
        arguments: The arguments text the "model" wrote (may be malformed).
        id: The call id; ``None`` gives ``call_<n>``, numbered per provider.
    """

    name: str
    arguments: str = "{}"
    id: str | None = None


@dataclass(frozen=True, slots=True)
class Delay:
    """Script step: sleep on the provider's clock."""

    seconds: float


@dataclass(frozen=True, slots=True)
class Fail:
    """Script step: raise ``error`` at this point of the stream."""

    error: Exception


@dataclass(frozen=True, slots=True, eq=False)
class Hold:
    """Script step: wait until ``release`` is set (by the test)."""

    release: asyncio.Event


ScriptStep: TypeAlias = StreamItem | RawToolCall | Delay | Hold | Fail
"""One step of a scripted response."""


@dataclass(frozen=True, slots=True)
class RecordedCall:
    """What one call to ``stream`` was given."""

    messages: tuple[Message, ...]
    tools: tuple[ToolSpec, ...]
    settings: StreamSettings


def response(
    text: str = "",
    *,
    reasoning: str = "",
    tool_calls: Sequence[RawToolCall] = (),
    usage: Usage | None = None,
    finish: FinishReason | None = None,
) -> tuple[ScriptStep, ...]:
    """Build a script: reasoning, then text, then tool calls, usage and finish.

    Args:
        text: The answer text (one delta); empty for none.
        reasoning: The reasoning text (one delta); empty for none.
        tool_calls: Tool calls, as the model would write them.
        usage: Token counts to report.
        finish: The finish reason; ``None`` lets the provider derive it.
    """
    steps: list[ScriptStep] = []
    if reasoning:
        steps.append(ReasoningDelta(reasoning))
    if text:
        steps.append(TextDelta(text))
    steps.extend(tool_calls)
    if usage is not None:
        steps.append(UsageReport(usage))
    if finish is not None:
        steps.append(Finish(finish, finish.value))
    return tuple(steps)


class ScriptedProvider:
    """A ``Provider`` that plays scripts instead of calling a model."""

    def __init__(
        self,
        scripts: Iterable[Sequence[ScriptStep]],
        *,
        clock: Clock | None = None,
    ) -> None:
        """Create the provider.

        Args:
            scripts: One script per expected call to ``stream``, in order.
            clock: Clock for :class:`Delay` steps. Required only when a script
                contains one.
        """
        self._scripts: Final[list[tuple[ScriptStep, ...]]] = [tuple(s) for s in scripts]
        self._clock: Final[Clock | None] = clock
        self._next_id = 0
        self.calls: Final[list[RecordedCall]] = []
        self.close_calls = 0

    @property
    def remaining(self) -> int:
        """Number of scripts not played yet."""
        return len(self._scripts) - len(self.calls)

    async def stream(
        self,
        messages: Sequence[Message],
        tools: Sequence[ToolSpec],
        *,
        settings: StreamSettings,
    ) -> AsyncGenerator[StreamItem, None]:
        """Play the next script.

        Raises:
            AssertionError: No script is left, or a ``Delay`` step is played
                without a clock: the test's script does not match what happened.
        """
        position = len(self.calls)
        if position >= len(self._scripts):
            raise AssertionError(
                f"ScriptedProvider: call {position + 1} was made but only "
                f"{len(self._scripts)} script(s) were given"
            )
        self.calls.append(RecordedCall(tuple(messages), tuple(tools), settings))
        completed: list[ToolCallComplete] = []
        finished = False
        had_calls = False
        for step in self._scripts[position]:
            if isinstance(step, Delay):
                if self._clock is None:
                    raise AssertionError("ScriptedProvider: a Delay step needs a clock")
                await self._clock.sleep(step.seconds)
            elif isinstance(step, Hold):
                await step.release.wait()
            elif isinstance(step, Fail):
                raise step.error
            elif isinstance(step, RawToolCall):
                done = self._parse(step, len(completed), tools)
                completed.append(done)
                had_calls = True
                yield ToolCallDelta(done.index, done.id, step.name, step.arguments)
            else:
                if isinstance(step, UsageReport | Finish):
                    # Calls are announced when the model has stopped, as with a server.
                    for call in completed:
                        yield call
                    completed = []
                finished = isinstance(step, Finish)
                yield step
        for call in completed:
            yield call
        if not finished:
            reason = FinishReason.TOOL_CALLS if had_calls else FinishReason.STOP
            yield Finish(reason, reason.value)

    def _parse(self, step: RawToolCall, index: int, tools: Sequence[ToolSpec]) -> ToolCallComplete:
        if step.id is not None:
            call_id = step.id
        else:
            self._next_id += 1
            call_id = f"call_{self._next_id}"
        return ToolCallComplete(
            index=index,
            id=ToolCallId(call_id),
            call=parse_native_call(step.name, step.arguments, tools),
        )

    def count_tokens(self, messages: Sequence[Message], tools: Sequence[ToolSpec]) -> int:
        """Estimate the prompt size of a request, in tokens (best effort)."""
        return estimate_request_tokens(messages, tools)

    async def close(self) -> None:
        """Record the call; there is nothing to release."""
        self.close_calls += 1

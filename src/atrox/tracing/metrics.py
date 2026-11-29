"""Per-turn and per-session metrics, computed from the event stream.

:class:`MetricsCollector` is fed every envelope of a session, in order, and adds up
what the evaluation suite and the cache checks need (``docs/DESIGN.md`` sections 6
and 11): tokens in and out, tokens served from the prompt cache, time to first
token, generation speed, tool calls, tool-call parse failures and repairs,
loop-guard triggers and compactions.

Everything is derived from lifecycle events, never from stream deltas, so the
numbers are the same whether or not the bus coalesced deltas for the tracer.
"""

from dataclasses import dataclass
from datetime import datetime
from typing import Final

from pydantic import BaseModel, ConfigDict, Field

from atrox.core import SessionId, TurnId
from atrox.events import (
    CompactionCompleted,
    CompactionFailed,
    ContextMaskApplied,
    Envelope,
    ErrorEvent,
    LoopGuardTriggered,
    ModelRequestStarted,
    ModelResponseComplete,
    ModelToolCallComplete,
    ToolCallCompleted,
    ToolCallDenied,
    ToolCallRequested,
    TurnEnded,
    TurnStarted,
    WarningEvent,
)

__all__ = ["MetricsCollector", "SessionMetrics", "Totals", "TurnMetrics"]

_MS_PER_SECOND: Final[int] = 1000
_RATIO_DIGITS: Final[int] = 4
_SPEED_DIGITS: Final[int] = 2


class Totals(BaseModel):
    """Counters shared by turn and session metrics.

    Token counts treat "not reported" as zero.

    Attributes:
        requests: Model requests made (retries included).
        input_tokens: Prompt tokens, cached ones included.
        output_tokens: Generated tokens, reasoning included.
        cached_input_tokens: Prompt tokens served from the model server's cache.
        reasoning_tokens: Generated tokens spent on reasoning.
        cache_hit_ratio: Cached over input tokens, counting only requests that
            reported both; ``None`` when none did. A sudden drop means the prompt
            prefix changed.
        generation_ms: Time spent generating: per request the server-reported
            generation time, else total time minus time to first token; a request
            that reported neither adds nothing.
        tokens_per_second: Output tokens per second of generation time, counting
            only requests that reported both; ``None`` when none did.
        tool_calls: Tool calls requested by the model.
        tool_errors: Tool calls that completed with ``is_error``.
        tool_denials: Tool calls refused by policy or the user.
        parse_failures: Tool calls whose arguments could not be parsed.
        parse_repairs: Tool calls that parsed only after repair.
        loop_guard_triggers: Times the loop guard fired.
        compactions: Compactions completed.
        compaction_failures: Compactions that failed.
        masks: Times old tool results were masked.
        warnings: ``warning`` events.
        errors: ``error`` events.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    requests: int = Field(ge=0)
    input_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)
    cached_input_tokens: int = Field(ge=0)
    reasoning_tokens: int = Field(ge=0)
    cache_hit_ratio: float | None
    generation_ms: int = Field(ge=0)
    tokens_per_second: float | None
    tool_calls: int = Field(ge=0)
    tool_errors: int = Field(ge=0)
    tool_denials: int = Field(ge=0)
    parse_failures: int = Field(ge=0)
    parse_repairs: int = Field(ge=0)
    loop_guard_triggers: int = Field(ge=0)
    compactions: int = Field(ge=0)
    compaction_failures: int = Field(ge=0)
    masks: int = Field(ge=0)
    warnings: int = Field(ge=0)
    errors: int = Field(ge=0)


class TurnMetrics(Totals):
    """Metrics of one turn.

    Attributes:
        turn_id: Id of the turn.
        complete: Whether ``turn.ended`` was seen. ``False`` for a turn that was
            still open when the tracer stopped (crash, cancellation).
        end_reason: The ``reason`` of ``turn.ended``, if it was seen.
        duration_ms: Time from ``turn.started`` to ``turn.ended`` (or to the last
            event seen, for an incomplete turn).
        time_to_first_token_ms: Time to first token of the turn's first model
            request that reported one.
    """

    turn_id: TurnId
    complete: bool
    end_reason: str | None
    duration_ms: int = Field(ge=0)
    time_to_first_token_ms: int | None


class SessionMetrics(Totals):
    """Metrics of a whole session, including events outside any turn.

    A resumed session gets one record per tracer run; each covers only the events
    of that run.

    Attributes:
        session_id: Id of the session.
        turns: Turns started.
        events: Envelopes seen by the tracer.
        missed_events: Events the tracer did not see, counted from gaps in ``seq``.
            Non-zero only if the tracer fell behind and the bus coalesced or dropped
            stream deltas for it.
        truncated: Whether the trace file hit its size cap.
    """

    session_id: SessionId
    turns: int = Field(ge=0)
    events: int = Field(ge=0)
    missed_events: int = Field(ge=0)
    truncated: bool


@dataclass
class _Tally:
    """Running sums; one for the session and one for the open turn."""

    requests: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cached_input_tokens: int = 0
    reasoning_tokens: int = 0
    generation_ms: int = 0
    tool_calls: int = 0
    tool_errors: int = 0
    tool_denials: int = 0
    parse_failures: int = 0
    parse_repairs: int = 0
    loop_guard_triggers: int = 0
    compactions: int = 0
    compaction_failures: int = 0
    masks: int = 0
    warnings: int = 0
    errors: int = 0
    first_token_ms: int | None = None
    # Only requests that reported both numbers of a ratio count towards it.
    cache_basis_tokens: int = 0
    cache_hit_tokens: int = 0
    timed_output_tokens: int = 0
    timed_generation_ms: int = 0

    def add(self, envelope: Envelope) -> None:  # noqa: PLR0912 - one branch per event type
        """Count one event."""
        event = envelope.event
        if isinstance(event, ModelRequestStarted):
            self.requests += 1
        elif isinstance(event, ModelResponseComplete):
            usage, timings = event.usage, event.timings
            self.input_tokens += usage.input_tokens or 0
            self.output_tokens += usage.output_tokens or 0
            self.cached_input_tokens += usage.cached_input_tokens or 0
            self.reasoning_tokens += usage.reasoning_tokens or 0
            if usage.input_tokens is not None and usage.cached_input_tokens is not None:
                self.cache_basis_tokens += usage.input_tokens
                self.cache_hit_tokens += usage.cached_input_tokens
            generation = timings.server_generation_ms
            if generation is None and timings.first_token_ms is not None:
                generation = max(0, timings.total_ms - timings.first_token_ms)
            if generation is not None:
                self.generation_ms += generation
                if usage.output_tokens is not None:
                    self.timed_output_tokens += usage.output_tokens
                    self.timed_generation_ms += generation
            if self.first_token_ms is None:
                self.first_token_ms = timings.first_token_ms
        elif isinstance(event, ModelToolCallComplete):
            if event.parse_status == "failed":
                self.parse_failures += 1
            elif event.parse_status == "repaired":
                self.parse_repairs += 1
        elif isinstance(event, ToolCallRequested):
            self.tool_calls += 1
        elif isinstance(event, ToolCallCompleted):
            self.tool_errors += int(event.is_error)
        elif isinstance(event, ToolCallDenied):
            self.tool_denials += 1
        elif isinstance(event, LoopGuardTriggered):
            self.loop_guard_triggers += 1
        elif isinstance(event, CompactionCompleted):
            self.compactions += 1
        elif isinstance(event, CompactionFailed):
            self.compaction_failures += 1
        elif isinstance(event, ContextMaskApplied):
            self.masks += 1
        elif isinstance(event, WarningEvent):
            self.warnings += 1
        elif isinstance(event, ErrorEvent):
            self.errors += 1

    def totals(self) -> dict[str, int | float | None]:
        """Return the fields of :class:`Totals`."""
        ratio = (
            round(self.cache_hit_tokens / self.cache_basis_tokens, _RATIO_DIGITS)
            if self.cache_basis_tokens
            else None
        )
        speed = (
            round(
                self.timed_output_tokens * _MS_PER_SECOND / self.timed_generation_ms,
                _SPEED_DIGITS,
            )
            if self.timed_output_tokens and self.timed_generation_ms
            else None
        )
        return {
            "requests": self.requests,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "cached_input_tokens": self.cached_input_tokens,
            "reasoning_tokens": self.reasoning_tokens,
            "cache_hit_ratio": ratio,
            "generation_ms": self.generation_ms,
            "tokens_per_second": speed,
            "tool_calls": self.tool_calls,
            "tool_errors": self.tool_errors,
            "tool_denials": self.tool_denials,
            "parse_failures": self.parse_failures,
            "parse_repairs": self.parse_repairs,
            "loop_guard_triggers": self.loop_guard_triggers,
            "compactions": self.compactions,
            "compaction_failures": self.compaction_failures,
            "masks": self.masks,
            "warnings": self.warnings,
            "errors": self.errors,
        }


@dataclass
class _OpenTurn:
    turn_id: TurnId
    started: datetime
    last_seen: datetime
    tally: _Tally


def _elapsed_ms(start: datetime, end: datetime) -> int:
    return max(0, round((end - start).total_seconds() * _MS_PER_SECOND))


class MetricsCollector:
    """Adds up the metrics of one session from its envelopes.

    Events between ``turn.started`` and ``turn.ended`` count towards that turn and
    the session; events outside a turn count towards the session only. A
    ``turn.started`` while a turn is open closes the open one as incomplete.
    """

    def __init__(self, session_id: SessionId) -> None:
        """Create an empty collector for ``session_id``."""
        self._session_id: Final[SessionId] = session_id
        self._session: Final[_Tally] = _Tally()
        self._turn: _OpenTurn | None = None
        self._finished: list[TurnMetrics] = []
        self._turns_started = 0
        self._events = 0
        self._missed = 0
        self._last_seq: int | None = None

    @property
    def turns(self) -> tuple[TurnMetrics, ...]:
        """Metrics of every finished turn, in order."""
        return tuple(self._finished)

    def observe(self, envelope: Envelope) -> TurnMetrics | None:
        """Count one envelope.

        Returns:
            The metrics of the turn this envelope finished, or ``None``.
        """
        self._events += 1
        if self._last_seq is not None and envelope.seq > self._last_seq + 1:
            self._missed += envelope.seq - self._last_seq - 1
        self._last_seq = envelope.seq
        self._session.add(envelope)

        event = envelope.event
        finished: TurnMetrics | None = None
        if isinstance(event, TurnStarted):
            finished = self.close_open_turn()
            self._turns_started += 1
            self._turn = _OpenTurn(event.turn_id, envelope.ts, envelope.ts, _Tally())
            return finished
        turn = self._turn
        if turn is None:
            return None
        turn.last_seen = envelope.ts
        turn.tally.add(envelope)
        if isinstance(event, TurnEnded):
            finished = self._build(turn, complete=True, end_reason=event.reason)
            self._finished.append(finished)
            self._turn = None
        return finished

    def close_open_turn(self) -> TurnMetrics | None:
        """Finish the open turn as incomplete, if there is one, and return its metrics."""
        turn = self._turn
        if turn is None:
            return None
        self._turn = None
        metrics = self._build(turn, complete=False, end_reason=None)
        self._finished.append(metrics)
        return metrics

    def session(self, *, truncated: bool = False) -> SessionMetrics:
        """Return the metrics of the session so far.

        Args:
            truncated: Whether the trace file hit its size cap.
        """
        return SessionMetrics.model_validate(
            {
                **self._session.totals(),
                "session_id": self._session_id,
                "turns": self._turns_started,
                "events": self._events,
                "missed_events": self._missed,
                "truncated": truncated,
            }
        )

    @staticmethod
    def _build(turn: _OpenTurn, *, complete: bool, end_reason: str | None) -> TurnMetrics:
        return TurnMetrics.model_validate(
            {
                **turn.tally.totals(),
                "turn_id": turn.turn_id,
                "complete": complete,
                "end_reason": end_reason,
                "duration_ms": _elapsed_ms(turn.started, turn.last_seen),
                "time_to_first_token_ms": turn.tally.first_token_ms,
            }
        )

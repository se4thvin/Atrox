"""What the status line shows, kept up to date from the event stream.

:class:`StatusModel` is plain data plus :meth:`StatusModel.apply`, which folds one
envelope into it. No Textual here, so it is tested without a terminal, and the
widget that draws it (``atrox.tui.statusbar``) holds no logic of its own.

Figures:

* **context** is the share of the model's window in use: the frozen prompt prefix
  and the history (``context.budget_updated``). The mark on the gauge is where
  tier-2 compaction starts: the prefix plus the compaction threshold's share of the
  history budget;
* **cache** is the share of the last request's prompt tokens the server took from
  its cache, when it reports that (LM Studio does not);
* **tok/s** is the generation speed of the last response (from the server's own
  timing when it sends one), and an estimate from the stream while one is arriving
  (shown with ``~``: about four characters per token).
"""

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from types import MappingProxyType
from typing import Final

from atrox.engine import LOOP_MACHINE_NAME
from atrox.events import (
    ContextBudgetUpdated,
    Envelope,
    ModelReasoningDelta,
    ModelRequestStarted,
    ModelResponseComplete,
    ModelTextDelta,
    ModelToolCallDelta,
    PolicyModeChanged,
    SessionTainted,
    StateChanged,
    ToolCallStarted,
)

__all__ = ["SANDBOX_MACHINE_NAME", "StatusModel", "taint_label"]

SANDBOX_MACHINE_NAME: Final[str] = "sandbox"
"""Name of the sandbox container's machine in ``state.changed`` events."""

_CHARS_PER_TOKEN: Final[float] = 4.0
_MIN_LIVE_SECONDS: Final[float] = 0.5
_MS_PER_S: Final[float] = 1000.0
_TAINT_LABEL_CHARS: Final[int] = 32
_ACTIVITY: Final[Mapping[str, str]] = MappingProxyType(
    {
        "idle": "ready",
        "awaiting_model": "thinking",
        "running_tools": "running tools",
        "awaiting_approval": "needs your answer",
        "compacting": "compacting",
        "done": "ready",
        "failed": "stopped",
        "interrupted": "stopped",
        "closed": "closed",
    }
)


def taint_label(kind: str, source: str) -> str:
    """Return a short label for a taint source: ``workspace: project``, ``mcp: mcp__web__f…``.

    A workspace is named by its last path component; anything else is cut to a few
    dozen characters (the full source is in the detail view).
    """
    if kind == "workspace":
        name = source.replace("\\", "/").rstrip("/").rsplit("/", 1)[-1]
        return f"workspace {name}" if name else "workspace"
    short = source if len(source) <= _TAINT_LABEL_CHARS else source[: _TAINT_LABEL_CHARS - 1] + "…"
    return f"{kind}: {short}"


@dataclass(slots=True)
class StatusModel:
    """The figures of the status line.

    Attributes:
        model: The model id requests are made with.
        mode: The permission mode (``default``, ``accept-edits``, ``plan``).
        guardrails: ``False`` while the master switch is off.
        tainted: Whether the session has read untrusted content (web pages,
            third-party tool output); ``None`` while the session does not say.
        taint_source: What tainted it, in a few words (``mcp: mcp__web__fetch``).
        taint_detail: Why, in the engine's words (for the detail view).
        sandbox: The backend: ``docker`` or ``host``.
        sandbox_state: The container's state, once an event reported one.
        compact_threshold: Fraction of the history budget at which the history is
            compacted (the mark on the gauge).
        prefix_tokens: Tokens of the frozen prompt prefix.
        history_tokens: Tokens of the history at the last request.
        history_budget_tokens: Tokens the history may use; 0 until known.
        window_tokens: The model's context window; 0 until known.
        cached_rate: Share of the last prompt served from the server's cache, or
            ``None`` if the server does not say.
        tokens_per_second: Generation speed; ``None`` until measured.
        speed_estimated: Whether ``tokens_per_second`` is the live estimate.
        loop_state: The agent loop's state, as in ``state.changed``.
        activity: What the agent is doing, in words.
    """

    model: str
    mode: str = "default"
    guardrails: bool = True
    tainted: bool | None = None
    taint_source: str = ""
    taint_detail: str = ""
    sandbox: str = "docker"
    sandbox_state: str | None = None
    compact_threshold: float = 0.8
    prefix_tokens: int = 0
    history_tokens: int = 0
    history_budget_tokens: int = 0
    window_tokens: int = 0
    cached_rate: float | None = None
    tokens_per_second: float | None = None
    speed_estimated: bool = False
    loop_state: str = "idle"
    activity: str = "ready"
    _stream_chars: int = 0
    _stream_started: datetime | None = None

    @property
    def context_fraction(self) -> float:
        """The share of the window in use (prompt prefix and history), 0 to 1 (0 until known)."""
        if self.window_tokens <= 0:
            return 0.0
        return min(1.0, (self.prefix_tokens + self.history_tokens) / self.window_tokens)

    @property
    def compact_mark(self) -> float:
        """Where on the same scale the history is compacted, 0 to 1."""
        if self.window_tokens <= 0:
            return self.compact_threshold
        at = self.prefix_tokens + self.compact_threshold * self.history_budget_tokens
        return min(1.0, at / self.window_tokens)

    def apply(self, envelope: Envelope) -> bool:  # noqa: PLR0911 - one exit per event type
        """Fold one envelope into the model; return whether anything shown changed."""
        event = envelope.event
        if isinstance(event, ModelTextDelta | ModelReasoningDelta):
            return self._streamed(len(event.text), envelope.ts)
        if isinstance(event, ModelToolCallDelta):
            return self._set_activity("writing a tool call")
        if isinstance(event, ContextBudgetUpdated):
            self.prefix_tokens = event.prefix_tokens
            self.history_tokens = event.history_tokens
            self.history_budget_tokens = event.history_budget_tokens
            self.window_tokens = event.window_tokens
            return True
        if isinstance(event, ModelRequestStarted):
            self._stream_chars = 0
            self._stream_started = None
            return False
        if isinstance(event, ModelResponseComplete):
            return self._completed(event)
        if isinstance(event, SessionTainted):
            self.tainted = True
            self.taint_source = taint_label(event.source_kind, event.source)
            self.taint_detail = event.detail
            return True
        if isinstance(event, PolicyModeChanged):
            self.mode = event.mode
            self.guardrails = event.guardrails == "on"
            return True
        if isinstance(event, ToolCallStarted):
            return self._set_activity(f"running {event.name}")
        if isinstance(event, StateChanged):
            return self._state_changed(event)
        return False

    def _set_activity(self, activity: str) -> bool:
        if activity == self.activity:
            return False
        self.activity = activity
        return True

    def _state_changed(self, event: StateChanged) -> bool:
        if event.machine == SANDBOX_MACHINE_NAME:
            self.sandbox_state = event.new
            return True
        if event.machine != LOOP_MACHINE_NAME:
            return False
        self.loop_state = event.new
        self.activity = _ACTIVITY.get(event.new, event.new)
        return True

    def _streamed(self, chars: int, ts: datetime) -> bool:
        if self._stream_started is None:
            self._stream_started = ts
        self._stream_chars += chars
        elapsed = (ts - self._stream_started).total_seconds()
        if elapsed < _MIN_LIVE_SECONDS:
            return False
        self.tokens_per_second = self._stream_chars / _CHARS_PER_TOKEN / elapsed
        self.speed_estimated = True
        return True

    def _completed(self, event: ModelResponseComplete) -> bool:
        if event.purpose != "turn":
            return False
        usage, timings = event.usage, event.timings
        if usage.input_tokens and usage.cached_input_tokens is not None:
            self.cached_rate = min(1.0, usage.cached_input_tokens / usage.input_tokens)
        generation_ms = timings.server_generation_ms
        if generation_ms is None and timings.first_token_ms is not None:
            generation_ms = timings.total_ms - timings.first_token_ms
        if usage.output_tokens and generation_ms:
            self.tokens_per_second = usage.output_tokens / (generation_ms / _MS_PER_S)
            self.speed_estimated = False
        return True

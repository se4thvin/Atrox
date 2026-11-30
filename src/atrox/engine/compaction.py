"""The compaction hook: how the loop hands the history to a compactor.

Compaction itself (tier 2 of ``docs/DESIGN.md`` section 6: handoff summary,
harness-generated facts, the last turns) belongs to ``atrox.context`` and arrives
with issue #13. The engine only defines *when* a :class:`Compactor` is called and
what happens to its answer:

* **At the safe point before a model request**, when :meth:`Compactor.due` says
  the history has outgrown its budget (trigger ``"threshold"``). A failure here is
  not fatal: the turn goes on, and after two failures in a row the loop stops
  asking for the rest of the turn.
* **When the model server refuses a request as too long**
  (``ContextLengthExceeded``, trigger ``"context_exceeded"``). If compaction
  works the request is made again; if not, the turn ends with reason
  ``"context_overflow"``.
* **When someone asked for it** (``Agent.request_compaction``, the TUI's
  ``/compact``; trigger ``"manual"``), at the next safe point. First
  :meth:`Compactor.precheck` is asked whether compacting can help at all: a
  short history is not compacted (a summary would be about as long as what it
  replaces, issue #118), and a ``context.nothing_to_compact`` warning says so
  without a model request. A manual compaction is not held back by earlier
  failures of the turn.

While the compactor runs, the loop is in ``COMPACTING``; an interrupt or the
turn's time cap cancels it and leaves the history as it was. On success the loop
*replaces* the history with the returned messages. That is the one exception to
"history is append-only" (``docs/ARCHITECTURE.md`` section 6, rule 1: append-only
*between compactions*), and it is recorded in the session file as a
``compaction`` record, so a resumed session loads the compacted history.

The loop publishes ``context.compaction_started`` / ``_completed`` / ``_failed``.
Without a compactor (``AgentDeps.compactor`` is ``None``) none of this happens and
an overflow ends the turn.

**Masking** (tier 1) has a hook of its own, :class:`Masker`, asked at the same safe
point just before the compactor. It is synchronous and makes no model call: it
returns the history with old tool results replaced by stubs, or ``None`` for
"leave it". The loop replaces the history as for a compaction (same session
record) and publishes ``context.mask_applied``. A masker that raises is reported
with an ``error`` event and the turn goes on.

**No request over the limit.** After both hooks, a history that is still larger
than the window allows (window minus output reserve minus prefix) is not sent:
some servers truncate such a prompt silently instead of refusing it. The loop
treats it like a refused request: compaction with trigger ``"context_exceeded"``,
and if that does not help the turn ends with ``"context_overflow"``.

The size that is checked is the harness's estimate of the whole prompt, scaled
by a :class:`HistorySizer` if there is one (``AgentDeps.sizer``): estimates can
be well below what the server counts, and the thresholds of the hooks above
are checked against the scaled size too.

The implementation of the hooks is ``atrox.context.ContextManager``, adapted to
these protocols by :class:`atrox.engine.ContextHooks`.

Contract for implementations:

* Return the **whole** new history (without the system message). It must be valid:
  every tool call answered. Otherwise the loop treats the compaction as failed.
* Do not touch the prompt prefix; it stays frozen.
* Model calls made by the compactor are its own business (it gets what it needs
  through its constructor). Raising, or returning ``None``, means "failed".
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, Protocol

from atrox.core import Message, TurnId
from atrox.engine.prompt import PromptPrefix

__all__ = [
    "CompactionRequest",
    "CompactionResult",
    "CompactionTrigger",
    "Compactor",
    "HistorySizer",
    "MaskResult",
    "Masker",
]

CompactionTrigger = Literal["threshold", "context_exceeded", "manual"]
"""Why the loop asks for a compaction (the ``trigger`` of ``context.compaction_started``)."""


@dataclass(frozen=True, slots=True)
class CompactionRequest:
    """What a compactor is given.

    Attributes:
        turn_id: The turn in progress.
        trigger: Why compaction was asked for.
        prefix: The frozen prompt prefix (read-only; for token accounting and for
            requests the compactor makes itself).
        history: The history to compact, oldest first, without the system message.
        history_tokens: Estimated tokens of ``history``.
        history_budget_tokens: Tokens the history may use (window minus output
            reserve minus prefix).
    """

    turn_id: TurnId
    trigger: CompactionTrigger
    prefix: PromptPrefix
    history: tuple[Message, ...]
    history_tokens: int
    history_budget_tokens: int


@dataclass(frozen=True, slots=True)
class CompactionResult:
    """What a compactor returns on success.

    Attributes:
        messages: The complete new history, oldest first.
        summary_tokens: Size of the handoff summary inside it, for the event.
    """

    messages: Sequence[Message]
    summary_tokens: int = 0


class Compactor(Protocol):
    """Shrinks a history that no longer fits. See the module docstring for the contract."""

    def due(self, history_tokens: int, history_budget_tokens: int) -> bool:
        """Say whether the history should be compacted before the next request."""
        ...

    def precheck(self, history: tuple[Message, ...], history_budget_tokens: int) -> str | None:
        """Say why compacting ``history`` cannot help, before anything is spent on it.

        Asked before a manual compaction, ahead of the memory handoff's model
        request. It must not call the model.

        Returns:
            Why not (shown to the user), or ``None`` to go ahead.
        """
        ...

    async def compact(self, request: CompactionRequest) -> CompactionResult | None:
        """Build the compacted history; ``None`` (or an exception) means it failed.

        Cancelled by the loop on interrupt and at the turn's time cap.
        """
        ...


@dataclass(frozen=True, slots=True)
class MaskResult:
    """What a masker returns when it masked something.

    Attributes:
        messages: The complete history, masked results replaced by stubs. Same
            messages in the same order otherwise.
        masked_results: Number of tool results replaced.
    """

    messages: Sequence[Message]
    masked_results: int


class Masker(Protocol):
    """Replaces old tool results by stubs when that is worth a cache break."""

    def mask(
        self, history: tuple[Message, ...], history_tokens: int, history_budget_tokens: int
    ) -> MaskResult | None:
        """Return the masked history, or ``None`` to leave the history as it is.

        Args:
            history: The history, oldest first, without the system message.
            history_tokens: Estimated tokens of ``history``.
            history_budget_tokens: Tokens the history may use.
        """
        ...


class HistorySizer(Protocol):
    """Turns a token estimate into the size the model server is expected to count."""

    def used_tokens(self, estimated_tokens: int) -> int:
        """Return ``estimated_tokens`` scaled by what the server has reported so far."""
        ...

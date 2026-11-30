"""The conversation view and the code that turns the event stream into its blocks.

:class:`Conversation` is the scrolling column of blocks (``atrox.tui.blocks``). It
follows the end while the user is there and stays put when they scrolled up to read.
It keeps at most :data:`MAX_BLOCKS` blocks; older ones are removed (the session file
and the trace keep everything), so a long session stays as fast as a short one.

:class:`EventView` folds envelopes into blocks. It is fed in batches by the
application's event pump and draws at the pump's frame rate: :meth:`EventView.apply`
only changes state (and mounts new blocks); :meth:`EventView.flush` draws the
streamed text and live output once per frame.

How events map to blocks:

======================================  ==============================================
``model.reasoning_delta``               the step's :class:`ReasoningBlock` (folded)
``model.text_delta``                    the step's :class:`AssistantBlock` (Markdown)
``model.response_complete``             corrects both if the final text differs (a
                                        tool call parsed out of the text)
``tool.requested`` .. ``tool.completed``  one :class:`ToolCard` per call
``context.*``                           one notice per masking; one per compaction,
                                        updated as it goes
``warning`` / ``error`` / loop guard    a notice
``turn.ended``                          a notice: done, interrupted, stopped, failed
======================================  ==============================================

Deltas of requests that are not the turn's own (a compaction summary, the memory
handoff) are not shown; their effect is.
"""

from collections.abc import Mapping, Sequence
from datetime import datetime
from typing import ClassVar, Final

from textual.containers import VerticalScroll
from textual.widget import Widget

from atrox.core import (
    AssistantMessage,
    Message,
    ReasoningPart,
    TextPart,
    ToolCallId,
    ToolMessage,
    UserMessage,
)
from atrox.events import (
    CompactionCompleted,
    CompactionFailed,
    CompactionProgress,
    CompactionStarted,
    ContextMaskApplied,
    Envelope,
    ErrorEvent,
    InterruptRequested,
    LoopGuardTriggered,
    ModelReasoningDelta,
    ModelRequestStarted,
    ModelResponseComplete,
    ModelTextDelta,
    ModelToolCallDelta,
    SteeringDelivered,
    ToolCallAwaitingApproval,
    ToolCallCompleted,
    ToolCallDenied,
    ToolCallRequested,
    ToolCallStarted,
    ToolOutputChunk,
    TurnEnded,
    TurnStarted,
    WarningEvent,
)
from atrox.tui.blocks import (
    AssistantBlock,
    Notice,
    NoticeKind,
    ReasoningBlock,
    ToolCard,
    ToolStatus,
    UserBlock,
)
from atrox.tui.text import NOTE_PREFIX, format_duration, format_tokens, plural

__all__ = ["MAX_BLOCKS", "REPLAY_MESSAGES", "Conversation", "EventView"]

MAX_BLOCKS: Final[int] = 400
"""Most blocks the view keeps mounted; older ones are removed."""

REPLAY_MESSAGES: Final[int] = 60
"""Messages of a resumed session's history shown when it opens."""

_TURN_PURPOSE: Final[str] = "turn"
_MS_PER_S: Final[int] = 1000
_FOLLOW_SLACK: Final[int] = 2
_COUNTED_DOWN: Final[frozenset[str]] = frozenset({"model.waiting", "model.back", "model.gave_up"})
"""Watchdog warnings (``Session.tell_model_status``) the UI's wait notice shows instead."""


class Conversation(VerticalScroll):
    """The scrolling column of conversation blocks."""

    DEFAULT_CSS: ClassVar[str] = """
    Conversation { height: 1fr; padding: 0 1; scrollbar-size-vertical: 1; }
    Conversation > .banner { margin: 1 0 1 0; }
    Conversation > .user { margin: 1 0 0 0; }
    Conversation > .assistant { margin: 1 0 0 2; height: auto; }
    Conversation > .assistant Markdown { margin: 0; padding: 0; }
    Conversation > .assistant MarkdownH1 { content-align: left middle; }
    Conversation > .reasoning { margin: 1 0 0 2; }
    Conversation > .tool { margin: 1 0 0 2; }
    Conversation > .notice { margin: 1 0 0 0; }
    """

    def __init__(self, *, max_blocks: int = MAX_BLOCKS) -> None:
        """Create an empty conversation that keeps at most ``max_blocks`` blocks."""
        super().__init__(id="conversation")
        self.can_focus = False
        self._max_blocks: Final[int] = max_blocks
        self.trimmed: int = 0

    @property
    def at_end(self) -> bool:
        """Whether the view shows the end of the conversation."""
        return self.max_scroll_y - self.scroll_y <= _FOLLOW_SLACK

    async def add(self, *blocks: Widget) -> None:
        """Mount ``blocks`` at the end and follow them if the end was in view."""
        follow = self.at_end
        await self.mount_all(blocks)
        excess = len(self.children) - self._max_blocks
        if excess > 0:
            old = list(self.children[:excess])
            self.trimmed += len(old)
            await self.remove_children(old)
        if follow:
            self.scroll_end(animate=False, immediate=False)

    def follow(self) -> None:
        """Scroll to the end if the end was in view (after a block grew)."""
        if self.at_end:
            self.scroll_end(animate=False, immediate=False)

    async def clear(self) -> None:
        """Remove every block."""
        await self.remove_children()


class EventView:
    """Folds the session's events into conversation blocks (see the module docstring)."""

    def __init__(self, conversation: Conversation) -> None:
        """Create the view over ``conversation``."""
        self.conversation: Final[Conversation] = conversation
        self.cards: dict[str, ToolCard] = {}
        self.expand_tools: bool = False
        self._purpose = _TURN_PURPOSE
        self._assistant: AssistantBlock | None = None
        self._reasoning: ReasoningBlock | None = None
        self._reasoning_started: datetime | None = None
        self._compaction: Notice | None = None
        # The running compaction's notice text (without the seconds) and its start.
        self._compaction_head = ""
        self._compaction_text = ""
        self._compaction_started: datetime | None = None
        self._turn_started: datetime | None = None
        self._running: dict[str, datetime] = {}
        # The answers of the running turn, frozen when it ends.
        self._answers: list[AssistantBlock] = []

    # --- applying events ----------------------------------------------------------------

    async def apply(self, envelope: Envelope) -> None:  # noqa: PLR0912 - one branch per event
        """Fold one envelope into the blocks; new blocks are mounted at once."""
        event, ts = envelope.event, envelope.ts
        if isinstance(event, ModelTextDelta | ModelReasoningDelta | ModelToolCallDelta):
            await self._delta(event, ts)
        elif isinstance(event, ModelRequestStarted):
            self._purpose = event.purpose
            if event.purpose == _TURN_PURPOSE:
                self._end_step(ts)
        elif isinstance(event, ModelResponseComplete):
            if event.purpose == _TURN_PURPOSE:
                await self._response_complete(event, ts)
        elif isinstance(event, ToolCallRequested):
            await self._tool_requested(event)
        elif isinstance(event, ToolCallAwaitingApproval):
            self._card_status(event.tool_call_id, ToolStatus.AWAITING_APPROVAL)
        elif isinstance(event, ToolCallDenied):
            self._card_status(event.tool_call_id, ToolStatus.DENIED, event.reason)
        elif isinstance(event, ToolCallStarted):
            self._running[event.tool_call_id] = ts
            self._card_status(event.tool_call_id, ToolStatus.RUNNING)
        elif isinstance(event, ToolOutputChunk):
            card = self.cards.get(event.tool_call_id)
            if card is not None:
                card.feed(event.text)
        elif isinstance(event, ToolCallCompleted):
            self._tool_completed(event)
        elif isinstance(event, TurnStarted):
            self._turn_started = ts
            self._end_step(ts)
        elif isinstance(event, TurnEnded):
            self._end_step(ts)
            await self._turn_ended(event, ts)
            await self._freeze_answers()
        elif isinstance(event, SteeringDelivered):
            if event.mode == "inject":
                tag = "note" if event.text.startswith(NOTE_PREFIX) else "steered"
                await self.conversation.add(UserBlock(event.text, tag=tag))
        elif isinstance(event, InterruptRequested):
            await self._notice(f"interrupting ({event.during})…", NoticeKind.WARNING)
        else:
            await self._context_or_message(envelope)

    async def _context_or_message(self, envelope: Envelope) -> None:
        event = envelope.event
        if isinstance(event, ContextMaskApplied):
            await self._notice(
                f"masked {plural(event.masked_results, 'old tool result')}: "
                f"{format_tokens(event.tokens_before)} → "
                f"{format_tokens(event.tokens_after)} tokens",
                NoticeKind.INFO,
            )
        elif isinstance(event, CompactionStarted):
            self._compaction_head = (
                f"compacting the conversation ({event.trigger}, "
                f"{format_tokens(event.tokens_before)} tokens)"
            )
            self._compaction_text = self._compaction_head + "…"
            self._compaction_started = envelope.ts
            self._compaction = Notice(self._compaction_text, NoticeKind.INFO)
            await self.conversation.add(self._compaction)
        elif isinstance(event, CompactionProgress):
            if self._compaction is not None:
                facts: list[str] = [event.phase]
                if event.detail:
                    facts.append(event.detail)
                if event.summary_tokens:
                    facts.append(f"{format_tokens(event.summary_tokens)} summary tokens")
                self._compaction_text = f"{self._compaction_head}: {', '.join(facts)}…"
                self._paint_compaction(envelope.ts)
        elif isinstance(event, CompactionCompleted):
            text = (
                f"compacted: {format_tokens(event.tokens_before)} → "
                f"{format_tokens(event.tokens_after)} tokens in "
                f"{format_duration(event.duration_ms)}"
            )
            await self._set_compaction(text, NoticeKind.DONE)
        elif isinstance(event, CompactionFailed):
            await self._set_compaction(f"compaction failed: {event.reason}", NoticeKind.WARNING)
        elif isinstance(event, WarningEvent):
            if event.code not in _COUNTED_DOWN:
                # Those steps are on screen already: the UI's own wait notice
                # (``atrox.tui.waiting``) counts them down; the trace keeps them.
                await self._notice(event.message, NoticeKind.WARNING)
        elif isinstance(event, ErrorEvent):
            await self._notice(event.message, NoticeKind.ERROR)
        elif isinstance(event, LoopGuardTriggered):
            await self._notice(
                f"loop guard: {event.kind} repeated {event.count} times ({event.action})",
                NoticeKind.WARNING,
            )

    async def _delta(
        self, event: ModelTextDelta | ModelReasoningDelta | ModelToolCallDelta, ts: datetime
    ) -> None:
        if self._purpose != _TURN_PURPOSE:
            return
        if isinstance(event, ModelReasoningDelta):
            if self._reasoning is None:
                self._reasoning = ReasoningBlock(expanded=False)
                self._reasoning_started = ts
                await self.conversation.add(self._reasoning)
            self._reasoning.feed(event.text)
            return
        self._finish_reasoning(ts)
        if isinstance(event, ModelTextDelta) and event.text:
            if self._assistant is None:
                self._assistant = AssistantBlock()
                self._answers.append(self._assistant)
                await self.conversation.add(self._assistant)
            self._assistant.feed(event.text)

    def _finish_reasoning(self, ts: datetime) -> None:
        block = self._reasoning
        if block is None or block.finished_ms is not None:
            return
        started = self._reasoning_started
        duration = round((ts - started).total_seconds() * _MS_PER_S) if started else None
        block.finish(duration)

    def _end_step(self, ts: datetime) -> None:
        self._finish_reasoning(ts)
        self._assistant = None
        self._reasoning = None
        self._reasoning_started = None

    async def _response_complete(self, event: ModelResponseComplete, ts: datetime) -> None:
        text = "".join(part.text for part in event.content if isinstance(part, TextPart))
        reasoning = "".join(part.text for part in event.content if isinstance(part, ReasoningPart))
        if reasoning.strip() and self._reasoning is None:
            self._reasoning = ReasoningBlock()
            await self.conversation.add(self._reasoning)
            self._reasoning.replace(reasoning)
        self._finish_reasoning(ts)
        assistant = self._assistant
        if assistant is None:
            if text.strip():
                self._assistant = AssistantBlock()
                self._answers.append(self._assistant)
                await self.conversation.add(self._assistant)
                await self._assistant.replace(text)
        elif assistant.text.strip() != text.strip():
            # The engine took something out of the streamed text (a tool call the
            # model wrote as text): show what is in the history.
            await assistant.replace(text)

    async def _tool_requested(self, event: ToolCallRequested) -> None:
        card = ToolCard(
            event.name, event.arguments, routed_name=event.routed_name, expanded=self.expand_tools
        )
        self.cards[event.tool_call_id] = card
        await self.conversation.add(card)

    def _card_status(self, tool_call_id: str, status: ToolStatus, note: str = "") -> None:
        card = self.cards.get(tool_call_id)
        if card is not None:
            card.set_status(status, note)

    def _tool_completed(self, event: ToolCallCompleted) -> None:
        self._running.pop(event.tool_call_id, None)
        card = self.cards.pop(event.tool_call_id, None)
        if card is None:
            return
        card.complete(
            is_error=event.is_error,
            content=event.content,
            duration_ms=event.duration_ms,
            exit_code=event.exit_code,
            capped=event.capped,
            raw_output_path=event.raw_output_path,
        )
        self.conversation.follow()

    async def _turn_ended(self, event: TurnEnded, ts: datetime) -> None:
        started = self._turn_started
        took = format_duration(round((ts - started).total_seconds() * _MS_PER_S)) if started else ""
        facts = " · ".join(part for part in (plural(event.steps, "step"), took) if part)
        reason = event.reason
        if reason == "completed":
            await self._notice(f"done  ·  {facts}", NoticeKind.DONE)
            return
        detail = f": {event.detail}" if event.detail else ""
        if reason == "interrupted":
            text = f"interrupted after {facts}. Send a message, or /continue to carry on."
            await self._notice(text, NoticeKind.WARNING)
        elif reason in ("step_limit", "token_limit", "time_limit"):
            limit = reason.replace("_", " ")
            await self._notice(
                f"stopped at the {limit}{detail} ({facts}). /continue carries on.",
                NoticeKind.WARNING,
            )
        else:
            await self._notice(f"turn ended: {reason}{detail} ({facts})", NoticeKind.ERROR)

    async def _freeze_answers(self) -> None:
        answers, self._answers = self._answers, []
        for block in answers:
            await block.freeze()

    async def _notice(self, text: str, kind: NoticeKind) -> None:
        await self.conversation.add(Notice(text, kind))

    async def _set_compaction(self, text: str, kind: NoticeKind) -> None:
        self._compaction_started = None
        if self._compaction is None:
            await self._notice(text, kind)
            return
        self._compaction.set(text, kind)
        self._compaction = None

    def _paint_compaction(self, now: datetime | None) -> None:
        """Draw the running compaction's notice with the seconds it has taken so far.

        A compaction makes one or two model requests (the handoff, the summary)
        whose text is not shown; the seconds keep the notice moving meanwhile.
        """
        notice, started = self._compaction, self._compaction_started
        if notice is None:
            return
        seconds = int((now - started).total_seconds()) if now and started else 0
        text = self._compaction_text + (f" {seconds} s" if seconds > 0 else "")
        if text != notice.text:
            notice.set(text)

    # --- drawing ------------------------------------------------------------------------

    async def flush(self, now: datetime | None = None) -> None:
        """Draw what changed since the last frame: streamed text, reasoning, live output."""
        if self._assistant is not None and self._assistant.dirty:
            await self._assistant.flush()
        if self._reasoning is not None and self._reasoning.dirty:
            self._reasoning.paint()
        self.tick(now)

    def tick(self, now: datetime | None) -> None:
        """Count the seconds of running tool calls and of a compaction; draw what changed."""
        if now is not None and self._compaction_started is not None:
            self._paint_compaction(now)
        for tool_call_id, card in self.cards.items():
            started = self._running.get(tool_call_id)
            if now is not None and started is not None:
                card.tick(int((now - started).total_seconds()))
            if card.dirty:
                card.paint()
        self.conversation.follow()

    def reset(self) -> None:
        """Forget the blocks of the current step (after the conversation was cleared)."""
        self._assistant = None
        self._reasoning = None
        self._compaction = None
        self._compaction_started = None
        self._answers = []
        self.cards.clear()
        self._running.clear()

    def set_expanded(self, expanded: bool) -> None:
        """Open or close every tool card and reasoning block on screen."""
        self.expand_tools = expanded
        for child in self.conversation.children:
            if isinstance(child, ToolCard | ReasoningBlock):
                child.toggle(expanded)

    # --- a resumed session's history ----------------------------------------------------

    async def replay(self, history: Sequence[Message], *, limit: int = REPLAY_MESSAGES) -> None:
        """Show the end of a stored conversation, as it was, without streaming."""
        shown = list(history[-limit:])
        if len(history) > len(shown):
            await self._notice(
                f"{plural(len(history) - len(shown), 'earlier message')} not shown",
                NoticeKind.INFO,
            )
        results = {
            message.tool_call_id: message for message in shown if isinstance(message, ToolMessage)
        }
        blocks: list[Widget] = []
        for message in shown:
            if isinstance(message, UserMessage):
                if message.text.strip():
                    blocks.append(UserBlock(message.text, tag="earlier"))
            elif isinstance(message, AssistantMessage):
                blocks.extend(_replayed_assistant(message, results))
        await self.conversation.add(*blocks)
        self.conversation.scroll_end(animate=False, immediate=False)


def _replayed_assistant(
    message: AssistantMessage, results: Mapping[ToolCallId, ToolMessage]
) -> list[Widget]:
    blocks: list[Widget] = []
    if message.text.strip():
        blocks.append(AssistantBlock(frozen_text=message.text))
    for call in message.tool_calls:
        card = ToolCard(call.name, call.parsed)
        result = results.get(call.id)
        if result is not None:
            card.output = result.text
            card.status = ToolStatus.ERROR if result.is_error else ToolStatus.OK
            card.add_class(f"-{card.status.name.lower()}")
        blocks.append(card)
    return blocks

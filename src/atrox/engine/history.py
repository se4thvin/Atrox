"""The conversation history: append-only, and always valid to send.

``docs/ARCHITECTURE.md`` section 6, rule 1: between compactions the history only
grows. :class:`History` therefore has no way to edit, remove or reorder a message;
the one other operation is :meth:`History.replace`, which is compaction
(``atrox.engine.compaction``).
The system message is not part of it; that belongs to the frozen prompt prefix
(``atrox.engine.prompt``).

A history is *valid* when every tool call of an assistant message is answered by a
tool message before the next assistant or user message. The engine keeps that
true on every path, including interrupts. A history that comes from disk can still
end with open calls (the process died while tools were running, or a fork cut
between a call and its result); :func:`missing_tool_results` builds the messages
that close them.
"""

from collections.abc import Iterable, Sequence
from typing import Final

from atrox.core import AssistantMessage, Message, ToolCallPart, ToolMessage

__all__ = ["LOST_RESULT_TEXT", "History", "missing_tool_results", "open_tool_calls"]

LOST_RESULT_TEXT: Final[str] = (
    "No result was recorded for this call: the session was interrupted before it "
    "finished. It may or may not have run. Check the current state before relying on it."
)
"""Result text given to a tool call that was open when a session stopped."""


class History:
    """The messages of one session after the system message, in order."""

    def __init__(self, messages: Iterable[Message] = ()) -> None:
        """Create a history holding ``messages``."""
        self._messages: Final[list[Message]] = list(messages)

    def append(self, message: Message) -> int:
        """Add ``message`` at the end and return its index."""
        self._messages.append(message)
        return len(self._messages) - 1

    def replace(self, messages: Iterable[Message]) -> None:
        """Swap the whole history for ``messages``. For compaction only.

        Everything the model server had cached after the prompt prefix is
        invalid afterwards, which is the price of a compaction and the reason
        nothing else may call this.
        """
        self._messages[:] = list(messages)

    @property
    def messages(self) -> tuple[Message, ...]:
        """All messages, oldest first."""
        return tuple(self._messages)

    def __len__(self) -> int:
        """Return the number of messages."""
        return len(self._messages)


def open_tool_calls(messages: Sequence[Message]) -> tuple[ToolCallPart, ...]:
    """Return the tool calls at the end of ``messages`` that have no result yet.

    Only the last assistant message can have open calls: nothing but its tool
    results may follow it in a history the engine wrote.
    """
    for index in range(len(messages) - 1, -1, -1):
        message = messages[index]
        if isinstance(message, AssistantMessage):
            answered = {
                later.tool_call_id
                for later in messages[index + 1 :]
                if isinstance(later, ToolMessage)
            }
            return tuple(call for call in message.tool_calls if call.id not in answered)
    return ()


def missing_tool_results(messages: Sequence[Message]) -> tuple[ToolMessage, ...]:
    """Return error results for the tool calls at the end of ``messages`` that have none.

    Returns:
        One ``ToolMessage`` (``is_error``, :data:`LOST_RESULT_TEXT`) per unanswered
        call, in call order; empty when the history is valid as it is.
    """
    return tuple(
        ToolMessage.from_text(call.id, LOST_RESULT_TEXT, is_error=True)
        for call in open_tool_calls(messages)
    )
